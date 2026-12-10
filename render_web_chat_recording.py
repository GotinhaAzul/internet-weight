"""Render a faithful transcript replay of two real SSE turns, not simulated output."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import subprocess
import textwrap

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1350, 15
BG, PANEL, INK, MUTED, ACCENT, BLUE, DIM = (
    "#0b1015", "#111a23", "#edf3f1", "#a4b4bf", "#8cebc9", "#89b5f4", "#293948")
FONT_ROOT=Path("/usr/share/fonts/truetype/dejavu")
def font(size, suffix=""):
    return ImageFont.truetype(str(FONT_ROOT/f"DejaVuSans{suffix}.ttf"),size)

LABEL=font(21,"-Bold")
SMALL=font(24)
BODY=font(32)
MONO=font(28,"Mono")
HEAD=font(53,"-Bold")
METRIC=font(44,"-Bold")


def num(v, digits=2):
    return f"{v:.{digits}f}".replace(".",",")


def lines(txt, width):
    return [x for row in txt.split("\n") for x in (textwrap.wrap(row,width,break_on_hyphens=False) or [""])]


def frames_from_sse(path):
    frames=[]
    for line in path.read_text().splitlines():
        row=json.loads(line)
        for choice in row["sse"].get("choices",[]):
            text=choice.get("delta",{}).get("content")
            if text:
                frames.append((row["elapsed_s"],text))
    return frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--preview",type=Path)
    p.add_argument("--repetition",action="store_true",help="mark a failed-answer reproduction")
    p.add_argument("--quality-failed",action="store_true",help="allow replay of a mechanically complete but failed quality test")
    a=p.parse_args()
    report=json.loads((a.run/"measurements.json").read_text())
    command=json.loads((a.run/"command.json").read_text())
    assert (report["verified"] or a.quality_failed) and report["memfd_open"] and report["swap_bytes"]==0
    assert len(report["requests"])==2
    turns=[]
    for index, sample in enumerate(report["requests"]):
        events=frames_from_sse(a.run/f"response-{index+1}.jsonl")
        assert "".join(t for _,t in events)==sample["text"]
        turns.append((command["prompts"][index],sample,events,[t for t,_ in events]))
    intro=3
    load=6
    lengths=[s["client_total_s"]+1.6 for _,s,_,_ in turns]
    outro=intro+load+sum(lengths)
    google="google-derived" in report["model"]
    full="full-experimental" in report["model"] or google
    staging=report["weights_staging"]
    size=(14_439_363_584 if google else 8_290_266_688 if full else staging["checkpoint_bytes"])/1e9
    startup=report["startup_ready_s"]
    fetch=staging["cold_s"] if full else staging["q4_fetch_s"]
    downloads=[]
    for l in (a.run/"server.log").read_text().splitlines():
        if l.startswith('{"iw_event": "download"'):
            e=json.loads(l)
            if "download_mib_s" in e and e["download_mib_s"]>0:
                t=e["checkpoint_bytes"]/2**20/e["download_mib_s"]
                downloads.append((t,e["checkpoint_bytes"]/1e9))
    download_times=[t for t,_ in downloads]
    rates=[s["llama_timings"]["predicted_per_second"] for _,s,_,_ in turns]
    ttft=[s["client_ttft_s"] for _,s,_,_ in turns]

    def frame(t):
        image=Image.new("RGB",(W,H),BG)
        d=ImageDraw.Draw(image)
        def put(x,y,s,f=SMALL,c=INK):
            d.text((x,y),s,font=f,fill=c)
        d.rounded_rectangle((42,40,1038,1310),radius=24,fill=PANEL,outline=DIM,width=2)
        for i,c in enumerate(("#ed8f93","#e5bd7b",ACCENT)):
            d.ellipse((75+28*i,75,89+28*i,89),fill=c)
        put(177,69,"INTERNET-WEIGHT   /   REGISTRO DA SESSÃO",LABEL,MUTED)
        d.line((78,111,1002,111),fill=DIM,width=2)
        put(78,147,"GEMMA 4 26B-A4B  /  GOOGLE QAT → TQ1 + Q2_K" if google else "GEMMA 4 26B-A4B  /  TQ1 + IQ1 + Q2_K" if full else "GEMMA 4 26B-A4B  /  MAPLE IQ2_XXS",LABEL,ACCENT)
        put(78,181,"Pesos pela web. Chat local.",HEAD)
        put(80,265,"CPU DA NUVEM   •   PESOS SÓ NA RAM   •   SEM SWAP",LABEL,MUTED)
        if t<intro:
            put(79,416,"Onde a qualidade falhou" if a.quality_failed else "Onde o teste travou" if a.repetition else "Dois turnos reais",HEAD)
            for i,txt in enumerate(("Um serviço Go recebe uma tarefa.", "E se cair depois de cobrar?", "O vídeo reproduz os fragmentos reais da API.")):
                put(82,538+i*55,txt,BODY,MUTED)
        elif t<intro+load:
            if full:
                put(80,418,"Da web para a RAM",HEAD)
                put(80,535,f"{num(size)} GB lidos pela web",METRIC,ACCENT)
                put(80,620,f"{num(staging['bytes']/1e9)} GB em RAM após requantizar",BODY,BLUE)
                put(82,717,f"{startup:.0f} s até o servidor ficar pronto",BODY)
                put(82,809,"Tempo de partida resumido nesta tela.",SMALL,MUTED)
                put(82,852,"A geração segue na cadência original.",SMALL,MUTED)
            else:
                elapsed=(t-intro)/load*startup
                i=bisect_right(download_times,elapsed)-1
                got=size if elapsed>=fetch else (downloads[i][1] if i>=0 else 0)
                put(80,418,"Carregando pela web",HEAD)
                put(80,528,f"{num(got)} GB / {num(size)} GB",METRIC,ACCENT)
                d.rounded_rectangle((81,618,997,653),radius=17,fill=DIM)
                if got>0.05:
                    d.rounded_rectangle((81,618,81+916*min(1,got/size),653),radius=17,fill=ACCENT)
                put(82,717,f"{elapsed:.0f} s de {startup:.0f} s até o servidor ficar pronto",BODY,BLUE)
                put(82,809,"Só esta etapa foi acelerada.",SMALL,MUTED)
                put(82,852,"A geração segue na cadência original.",SMALL,MUTED)
        elif t<outro:
            pos=t-intro-load
            i=int(pos>=lengths[0])
            local=pos-(lengths[0] if i else 0)
            prompt,sample,events,times=turns[i]
            response="".join(x for _,x in events[:bisect_right(times,local)])
            put(80,330,f"PEDIDO {i+1:02d}  /  API LOCAL",LABEL,BLUE)
            prompt_rows=lines(prompt,54)
            for j,txt in enumerate(prompt_rows):
                put(80,370+42*j,txt,BODY)
            y=402+42*len(prompt_rows)
            d.line((80,y,997,y),fill=DIM,width=2)
            put(80,y+24,"MODELO  /  STREAM ORIGINAL",LABEL,ACCENT)
            output_rows=lines(response,51)
            limit=(1160-y-65)//35
            for j,txt in enumerate(output_rows[-limit:]):
                put(80,y+62+35*j,txt,MONO)
            status="fim do turno" if local>=sample["client_total_s"] else (
                "gerando" if local>=sample["client_ttft_s"] else "processando o prompt")
            put(80,1197,f"{num(min(local,sample['client_total_s']),1)} s   •   {status}",SMALL,MUTED)
        else:
            put(80,356,"Rápido, mas sem qualidade" if a.quality_failed else "Rápido, mas em repetição" if a.repetition else "Resultado medido",HEAD)
            rows=[("GERAÇÃO",f"{num(min(rates),1)}–{num(max(rates),1)} tok/s"),
                  ("PRIMEIRO TEXTO",f"{num(min(ttft))}–{num(max(ttft))} s"),
                  ("PICO ESTIMADO: PESOS + PROCESSOS",f"{num(report['peak_budgeted_bytes']/1e9)} GB")]
            for i,(key,val) in enumerate(rows):
                y=473+i*133
                put(80,y,key,LABEL,MUTED)
                put(80,y+35,val,METRIC,ACCENT)
            notes=("Gerou rápido, mas não respondeu direito.",
                   "MAPLE: 48 de 128 especialistas por camada.",
                   "Este teste não valida chat utilizável.") if a.repetition else (
                   "2 turnos na mesma conversa, sem novo download.",
                   "MAPLE: 48 de 128 especialistas por camada.",
                   "Não é o checkpoint 26B integral.")
            if full:
                notes=("128 especialistas por camada; sem poda.",
                       "Origem Google. Requantização experimental." if google else "Pesos requantizados; não é BF16.",
                       "Falhou nos turnos e no teste de 2 + 2." if a.quality_failed else "Teste com CPU da nuvem, sem swap.")
            for i,txt in enumerate(notes):
                put(80,935+44*i,txt,SMALL,MUTED)
        d.line((80,1253,997,1253),fill=DIM,width=2)
        put(80,1272,"LOGS REAIS   /   DEZ 2026",LABEL,MUTED)
        return image

    if a.preview:
        frame(outro+1).save(a.preview)
    cmd=["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-f","rawvideo",
         "-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0","-an",
         "-c:v","libx264","-threads","3","-preset","fast","-crf","21","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(a.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as pipe:
        for n in range(math.ceil((outro+5)*FPS)):
            pipe.stdin.write(frame(n/FPS).tobytes())
        pipe.stdin.close()
        if pipe.wait()!=0:
            raise RuntimeError("video encoding failed")


if __name__=="__main__":
    main()
