import re,sys
s=open(sys.argv[1]).read()
figs=re.findall(r"^!\[[^\]]+\]\(figures/([^)]+)\.png\)",s,re.M)
fig={n:i+1 for i,n in enumerate(figs)}
tabs=re.findall(r"^Bảng:.*\{#tab:(\w+)\}",s,re.M)
tab={n:i+1 for i,n in enumerate(tabs)}
s=re.sub(r"\s*\{#tab:\w+\}","",s); s=s.replace("`","")
def f(m):
    k=m.group(1)
    if k not in fig: print("MISSING fig",k,file=sys.stderr); return "?"
    return str(fig[k])
def t(m):
    k=m.group(1)
    if k not in tab: print("MISSING tab",k,file=sys.stderr); return "?"
    return str(tab[k])
s=re.sub(r"@fig:([\w]+)",f,s); s=re.sub(r"@tab:(\w+)",t,s)
open(sys.argv[2],'w').write(s)
print(len(fig),"figs",len(tab),"tabs")
