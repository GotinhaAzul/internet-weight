"""Group exact expert spans; a bounded gap can trade HTTP requests for bytes."""
from layout import M

def group_spans(spans,gap=0,max_extra_ratio=.10):
    spans=sorted(spans)
    extra=int(sum(b-a for a,b in spans)*max_extra_ratio)
    groups=[]
    for a,b in spans:
        if groups:
            group=groups[-1]
            end=group[-1][1]
            if a<end:
                raise ValueError('overlapping spans')
            hole=a-end
            if hole<=gap and hole<=extra and b-group[0][0]<=8*M:
                group.append((a,b))
                extra-=hole
                continue
        groups.append([(a,b)])
    return groups
