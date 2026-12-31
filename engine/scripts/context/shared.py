"""Two-pass treatment of long histories. 64 stripes in the original order."""
from pathlib import Path
import re
from ring import one
SIG="T Q,T Kcache,T Vcache,T GATE,uint PATH,uint CTL,T* Y"
def add(g,original,buf,cap,geometry,threshold=4096,heads=2,chain=None,tree_width=8):
    assert tree_width in (8,12,16) and (not chain or tree_width==8)
    rows=chain or tree_width
    if tree_width!=8:
        assert g.sizes[buf[4]]==4*rows*(rows+1)
        original=one(original,"clamp(PATH[m*9u],1u,8u)",f"clamp(PATH[m*{rows+1}u],1u,{rows}u)")
        original=one(original,"min(7u,PATH[m*9u+1u+a-prefix])",
                     f"min({rows-1}u,PATH[m*{rows+1}u+1u+a-prefix])")
    if chain:
        assert 8<=chain<=128 and chain%8==0
        original=one(original,"prefix+clamp(PATH[m*9u],1u,8u)","prefix+m+1u")
        original=one(original,"a<prefix?a:prefix+min(7u,PATH[m*9u+1u+a-prefix])","a")
    if not geometry:
        g.add("attention_fa",SIG,original,buf,1024,1024,rows*16//heads,CAP=cap,HQ=heads,ROUND_MODE=0,WITH_GATE=True)
        return
    dims,*config=geometry.split("_")
    rp,hp,sg=map(int,dims.split("x"))
    assert rp in (1,2,4,8,12,16) and rows%rp==0 and hp in (1,2,4) and sg in (1,2,4,8,16,32)
    assert threshold>=4096 and rp*hp<=16
    if not hasattr(g,"long_partial"):
        g.long_partial=[g.bytes(rows*16*64*128*2),g.bytes(rows*16*64*2*4)]
    src=Path(__file__).with_name("shared_attention.metal").read_text()
    if tree_width!=8:
        src=one(src,"if(i-prefix<8u)",f"if(i-prefix<{rows}u)")
        src=one(src,"clamp(PATH[row*9u],1u,8u)",f"clamp(PATH[row*{rows+1}u],1u,{rows}u)")
        src=one(src,"min(7u,PATH[row*9u+1u+i-prefix])",
                f"min({rows-1}u,PATH[row*{rows+1}u+1u+i-prefix])")
    if chain:
        # The 65th through 80th rows can supply two new positions per stripe.
        src=one(src,"if(i-prefix<8u) {","for(;i-prefix<"+str(chain)+"u;i+=64u) {")
        src=one(src,"i-prefix<clamp(PATH[row*9u],1u,8u)","i-prefix<=row")
        src=one(src,"prefix+min(7u,PATH[row*9u+1u+i-prefix])","i")
    start=original.index("float z=0.0f;")
    end=original.index("best[j][part]=high;")+len("best[j][part]=high;")
    assert src.count("// ONLINE_REDUCE")==2
    src=src.replace("// ONLINE_REDUCE",original[start:end].replace("[j][part]","[j]"))
    if config:
        from stripe import transform
        assert len(config)==1
        flags,_,update=config[0].partition("m")
        src=transform(src,rows,hp,rp,sg,flags)
        if update:
            from scale_update import replace
            assert int(update)<6 or rp*hp==4
            src=replace(src,int(update))
    stem="fa_"+geometry+"_"+str(threshold)
    g.add(stem+"_write","T Q,T Kcache,T Vcache,uint PATH,uint CTL,T* PART,float* COLS",
          src,buf[:3]+buf[4:6]+g.long_partial,2048,32*sg,rows*16//(hp*rp),CAP=cap,HP=hp,RP=rp,THRESH=threshold)
    idx=original.index("#pragma clang loop unroll(disable)")
    end=original.index("// For HQ=2")
    merge=original[:idx]+"""
if(prefix>=THRESH){
    #pragma clang loop unroll(full)
    for(int j=0;j<HQ;j++){
        #pragma clang loop unroll(full)
        for(int p=0;p<2;p++){
            const uint off=(base+j)*64u+sg+32u*p;
            const float2 e=*(device const float2*)(COLS+off*2u);
            best[j][p]=e.x;
            weight[j][p]=e.y;
            acc[j][p]=float4(*(device const B4*)(PART+off*128u+4*lane));
        }
    }
}else{
"""+original[idx:end]+"\n}\n"+original[end:]
    g.add(stem+"_merge",SIG+",T PART,float COLS",merge,buf+g.long_partial,
          1024,1024,rows*16//heads,CAP=cap,HQ=heads,ROUND_MODE=0,WITH_GATE=True,THRESH=threshold)
