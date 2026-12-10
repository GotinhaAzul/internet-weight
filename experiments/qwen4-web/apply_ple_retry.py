"""Patch the pinned PLE implementation to retry only rate-limited requests."""
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
assert s.count('#include <chrono>')==1
s=s.replace('#include <chrono>','#include <chrono>\n#include <thread>',1)
a=s.index('        auto last_progress = start;')
b=s.index('        for (auto & r : reads) {\n            if (!r.post.empty())',a)
pump=s[a:b].rstrip()
add='''        // Keep completed ranges; only the 429s are submitted again.
        size_t repeat_count = 0;
        const unsigned max_retries = 3;
        for (unsigned attempt = 0; ; ++attempt) {
'''+''.join("    "+line+"\n" for line in pump.splitlines())+'''
            std::vector<range_read *> limited;
            curl_off_t delay = 2u << std::min(attempt, max_retries);
            for (auto & r : reads) {
                if (r.status == 429) {
                    limited.push_back(&r);
                    curl_off_t retry_after = 0;
                    if (curl_easy_getinfo(r.easy.get(), CURLINFO_RETRY_AFTER, &retry_after) == CURLE_OK) {
                        delay = std::max(delay, retry_after);
                    }
                } else if (r.status != (r.post.empty() ? 206 : 200) || r.result != CURLE_OK) {
                    // Do not conceal unrelated permanent errors with a retry.
                    throw std::runtime_error("PLE web: invalid range response (HTTP " + std::to_string(r.status) +
                        ", " + curl_easy_strerror(r.result) + ", offset " + std::to_string(r.first) + ")");
                }
            }
            if (limited.empty()) {
                break;
            }
            if (attempt >= max_retries || delay > 60) {
                throw std::runtime_error("PLE web: HTTP 429 retry budget exhausted; try again later");
            }
            if (telemetry) {
                std::fprintf(stderr, "{\\"iw_event\\":\\"ple_retry\\",\\"http\\":429,\\"attempt\\":%u,"
                            "\\"wait_seconds\\":%lld,\\"ranges\\":%zu}\\n",
                            attempt + 1, static_cast<long long>(delay), limited.size());
                std::fflush(stderr);
            }
            std::this_thread::sleep_for(std::chrono::seconds(delay));
            for (auto * r : limited) {
                auto * easy = r->easy.get();
                if (curl_multi_remove_handle(multi.get(), easy) != CURLM_OK) {
                    throw std::runtime_error("PLE web: cannot detach rate-limited range");
                }
                r->status = 0;
                r->result = CURLE_FAILED_INIT;
                r->body.clear();
                r->content_range.clear();
                r->encoding.clear();
                r->etag.clear();
                r->protocol.clear();
                if (curl_multi_add_handle(multi.get(), easy) != CURLM_OK) {
                    throw std::runtime_error("PLE web: cannot retry rate-limited range");
                }
                ++repeat_count;
            }
        }
'''
s=s[:a]+add+s[b:]
assert s.count('requests += reads.size();')==1
s=s.replace('requests += reads.size();','requests += reads.size() + repeat_count;',1)
p.write_text(s)
