src=open("/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments/deep.py").read(); src=src[:src.index('D="../../Datasets/"')]
exec(src); import matching
def correct(a,b):
    """do most matched points really show the same 3D spot? (within 12 px after moving them from a to b using depth)"""
    P,Q=L.match(a,b); d=R.depth(a); u,v=P[:,0],P[:,1]; z=d[v.round().astype(int).clip(0,639),u.round().astype(int).clip(0,639)]; z=np.where(np.isfinite(z),z,1e4)
    Ra,t=R.camera(a); W=np.stack([z,(u-320)/320*z,(v-320)/320*z],1)@Ra.T+t; uu,vv,_=R.look_up(W,b); return float((np.hypot(uu-Q[:,0],vv-Q[:,1])<12).mean())>=.5
pos=lambda k:R.camera(k)[1]
def link(a,b,th): n=len(L.match(a,b)[0]); return (n,a,b) if n>=th else None
def solve(C,th,look,tr_hits,allowed=None):
    fr=C["frames"]; names=sorted(fr); task=pf.Task("t",C["requester"],"t"); task.reports={n:[] for n in names}; truth={}; k=0
    for x,y in itertools.combinations(names,2):
        if allowed and not allowed(x,y): continue
        fx,fy=fr[x],fr[y]; l=link(fx,fy,th); k+=1
        if l is None and look:
            c=[link(v,fy,th) for v in C["can_move_to"][x] if np.linalg.norm(pos(v)-pos(fy))>=5]+[link(fx,v,th) for v in C["can_move_to"][y] if np.linalg.norm(pos(v)-pos(fx))>=5]; k+=len(c)
            c=[z for z in c if z]; l=max(c,key=lambda z:z[0]) if c else None
        if l: truth[frozenset((x,y))]=correct(l[1],l[2]); task.links.append((x,{},y,{},l[0]/(l[0]+20)))
    task.target_hits=tr_hits; ch,_=pf.PathFinderAgent([]).best_chain(task,C["requester"]); o="missed"
    if ch is not None:
        ok=R.is_target(C,fr[ch[-1][0]],ch[-1][1]); prev=C["requester"]
        for n,_,_ in ch[:-1]: ok&=truth[frozenset((prev,n))]; prev=n
        o="right" if ok else "wrong"
    return o,sum(truth.values()),len(truth),k
BX=json.load(open("case_boxes.json"))
for th in (12,) if which=="sift" else (31,46,62,90):
    for look in(0,1):
        for g in("now","move","never"):
            res=[]
            for c,C in E.CASES.items():
                if C["group"]!=g: continue
                L.BOX={}; tr=next((n,o) for n in C["frames"] for o in L.boxes(C["frames"][n]) if o["label"]==C["target_label"] and R.is_target(C,C["frames"][n],o)); res.append(solve(C,th,look,{tr[0]:(tr[1],.9)}))
            cn=lambda o:sum(r[0]==o for r in res); print(f"th {th} {g:6} {'look again' if look else 'stay':11} right {cn('right') if g!='never' else cn('missed')}/20 wrong {cn('wrong') if g!='never' else 20-cn('missed')} missed {cn('missed') if g!='never' else 0} | links {sum(r[1] for r in res)} of {sum(r[2] for r in res)} | photo comparisons {sum(r[3] for r in res)}",flush=True)
    for words in(0,1):
        res=[]
        for p in sorted(glob.glob("scenarios/case_*.json")):
            C=json.load(open(p)); t=open(glob.glob(f"bench_logs_nbhd_context_only/**/{C['case_id']}.txt",recursive=True)[0]).read(); fr=C["frames"]; O={}
            for n in fr:
                d=re.findall(r'"([^"]*)"',re.search(rf"{n} -> path_finder observation_report\s+(.*)",t)[1]); O[n]=[]
                for o,x in zip(BX[fr[n]],d):
                    pre,_,post=x.partition(" made of "); O[n].append({**o,"description":x,"attributes":{"color":pre[:-len(o["label"])].strip() or None,"material":post or None}})
            hits={f"robot_{k}":(next(o for o in BX[k] if o["object_id"]==i),cf) for k,(i,cf) in L.target_hits(C["case_id"]).items()}
            res.append((C["kind"],)+solve(C,th,0,hits,(lambda x,y:any(pf.same_kind(a,b) and matching.object_similarity(a,b)>=1 for a in O[x] for b in O[y])) if words else None))
        cn=lambda k,o:sum(r[0]==k and r[1]==o for r in res); print(f"th {th} OLD30 words-first={words}: right {cn('positive','right')}/20 wrong {cn('positive','wrong')} | false {10-cn('negative','missed')}/10 | links {sum(r[2] for r in res)} of {sum(r[3] for r in res)} | photo comparisons {sum(r[4] for r in res)}",flush=True)
