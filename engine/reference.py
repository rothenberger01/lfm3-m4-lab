import json,sys,time
def oracle(c):
    from setup_model import load
    from mlx_lm.generate import generate_step,generation_stream
    import mlx.core as mx
    model,_=load()
    p=mx.array(c["tokens"])
    mx.eval(p)
    out=[]
    t=time.perf_counter()
    it=generate_step(p,model,max_tokens=c["cap"],prefill_step_size=2048)
    for tok,_ in it:
        out.append(int(tok))
        if len(out)==1:first=time.perf_counter()
        if tok==124900 or len(out)==c["cap"]:break
    it.close();mx.synchronize(generation_stream)
    return dict(ids=out,ttft_ms=1000*(first-t),total_ms=1000*(time.perf_counter()-t))

if __name__ == "__main__":
    print(json.dumps(oracle(json.load(sys.stdin))))
