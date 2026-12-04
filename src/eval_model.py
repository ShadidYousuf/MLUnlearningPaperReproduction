"""usage: eval_model.py <tag> <full|phi> [adapter_dir] [--sets a,b,c]"""
import sys, time
from common import *
from eval_lib import evaluate
TEST = ["forget_train", "forget_test", "forget_test_para", "retain_test", "ra_test", "wf_test", "ood_test"]
def run(tag, base, adapter=None, sets=TEST):
    tok = get_tok(); t = time.time()
    m = load_lm({"full": FULL, "phi": "microsoft/phi-1_5"}[base])
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, CKPT / adapter).eval()
    print(f"== {tag}", flush=True); out, items = evaluate(m, tok, sets)
    RES.mkdir(exist_ok=True); json.dump(dict(metrics=out, items=items), open(RES / f"eval_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"time {time.time()-t:.0f}s  peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    s = [x.split("=")[1].split(",") for x in sys.argv if x.startswith("--sets=")]
    run(a[0], a[1], a[2] if len(a) > 2 else None, s[0] if s else TEST)
