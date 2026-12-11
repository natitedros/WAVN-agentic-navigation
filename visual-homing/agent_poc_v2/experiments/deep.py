import os,sys,time,json,glob,re,itertools,random,numpy as np
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments")
import active_eval as E; L,R,M,pf,cv2,torch=E.L,E.R,E.M,E.pf,E.cv2,E.torch
from PIL import Image
which=sys.argv[1]
if which!="sift":
    from transformers import AutoImageProcessor, AutoModelForKeypointMatching, AutoModel
    mid={"lightglue":"ETH-CVG/lightglue_superpoint","eloftr":"zju-community/efficientloftr"}[which]
    proc=AutoImageProcessor.from_pretrained(mid); model=AutoModelForKeypointMatching.from_pretrained(mid).cuda().eval()
    print("parameters %.1fM"%(sum(p.numel() for p in model.parameters())/1e6))
    cache={}; T=[0,0]
    def deep(a,b):
        if a>b: p,q=deep(b,a); return q,p
        key=(L.IMG[a],L.IMG[b])
        if key not in cache:
            t=time.time(); ims=[[Image.open(x).convert("RGB") for x in key]]
            with torch.no_grad(): o=model(**proc(ims,return_tensors="pt").to("cuda"))
            o=proc.post_process_keypoint_matching(o,[[(i.height,i.width) for i in ims[0]]],threshold=.2)[0]
            P,Q=o["keypoints0"].cpu().numpy().astype(np.float64),o["keypoints1"].cpu().numpy().astype(np.float64); r=(np.zeros((0,2)),)*2
            if len(P)>=8:
                try: F,m=cv2.findFundamentalMat(P,Q,cv2.USAC_MAGSAC,1.5,.999,5000)
                except cv2.error: m=None
                if m is not None: m=m.ravel()>0; r=(P[m],Q[m])
            cache[key]=r; T[0]+=time.time()-t; T[1]+=1
        return cache[key]
    L.match=deep
ROWS={}
def dev(name,folder):
    """same pairs for every matcher: prints nothing, returns {bin:[points]}"""
    w,_=E.info(folder); r=E.Referee(w); keep=L.IMG; L.IMG={f["key"]:f["image"] for f in w["frames"]}; L._f.clear(); L._m.clear(); E._t.clear()
    ks=sorted(L.IMG); rng=random.Random(0); pairs=list(itertools.combinations(ks,2)); rng.shuffle(pairs); out={k:[] for k in("20-50%","50-80%","80%+","none")}
    for a,b in pairs:
        Ra,Rb=r.camera(a),r.camera(b); d=np.linalg.norm(Ra[1]-Rb[1]); full=len(out["none"])>=300
        if d>40 and full: continue
        an=np.degrees(np.arccos(np.clip(Ra[0][:,0]@Rb[0][:,0],-1,1))); o=[]
        for x,y in((a,b),(b,a)):
            P=r.world_points(x,step=16); o.append(float(r.look_up(P,y)[2].mean()) if len(P) else 0)
        o=max(o)
        if o<.005: k="none"
        elif an<=60 and o>=.2: k="20-50%" if o<.5 else "50-80%" if o<.8 else "80%+"
        else: continue
        if len(out[k])<(300 if k=="none" else 100): out[k].append(len(L.match(a,b)[0]))
        if full and all(len(out[k])>=100 for k in("20-50%","50-80%","80%+")): break
    L.IMG=keep; L._f.clear(); L._m.clear(); E._t.clear(); return out
D="../../Datasets/"; dv={n:dev(n,D+f) for n,f in(("P1001","ModularNeighborhood/Data_diff/P1001"),("P1003","ModularNeighborhood/Data_diff/P1003"),("Antiquity","Antiquity3D/Antiquity3D/Data_diff/P1000"))}
neg=sorted(dv["P1001"]["none"]+dv["P1003"]["none"]); print("neighbourhood unrelated pairs, highest point counts",neg[-6:])
TH=12 if which=="sift" else next(t for t in range(8,400) if np.mean([n>=t for n in neg])<=.005)
print(f"=== {which}: threshold {TH} points")
for n,o in dv.items(): print("  ",n," ".join(f"{k}: {sum(x>=TH for x in v)}/{len(v)}" for k,v in o.items()),flush=True)
def summary(rows,label): print(label,flush=True)
for th in sorted({TH,TH*2}):
    L.best_link.__defaults__=(th,4); L.BOX={}
    res=[E.run(c) for c in E.CASES]
    for g in("now","move","never"):
        x=[r for r in res if r[1]==g]
        for m in("sift stay","sift look again"):
            c=lambda o:sum(r[2][m][0]==o for r in x); print(f"  th {th:3} NEW {g:6}{m.replace('sift ',''):11} right {c('right')}/20 wrong {c('wrong')} missed {c('missed')} | links {sum(r[2][m][1] for r in x)} of {sum(r[2][m][2] for r in x)}",flush=True)
    # original 30 cases, with run D's words as optional first filter
    BX=json.load(open("case_boxes.json")); L.BOX=BX; import matching
    OLD=[json.load(open(p)) for p in sorted(glob.glob("scenarios/case_*.json"))]
    for filt in("none","words"):
        cnt={}; made=true=photos=0
        for C in OLD:
            t=open(glob.glob(f"bench_logs_nbhd_context_only/**/{C['case_id']}.txt",recursive=True)[0]).read(); fr=C["frames"]; names=sorted(fr); O={}
            for n in names:
                d=re.findall(r'"([^"]*)"',re.search(rf"{n} -> path_finder observation_report\s+(.*)",t)[1]); O[n]=[]
                for o,x in zip(BX[fr[n]],d):
                    pre,_,post=x.partition(" made of "); O[n].append({**o,"description":x,"attributes":{"color":pre[:-len(o["label"])].strip() or None,"material":post or None}})
            task=pf.Task("t",C["requester"],"t"); task.reports=O; truth={}; used=set()
            for x,y in itertools.combinations(names,2):
                if filt=="words" and not any(pf.same_kind(a,b) and matching.object_similarity(a,b)>=1 for a in O[x] for b in O[y]): continue
                photos+=1; l=L.best_link(fr[x],fr[y])
                if l: n,a,p,b,q=l; s=R.same_object(a,p,b,q); truth[frozenset((x,y))]=s; made+=1; true+=s; task.links.append((x,p,y,q,n/(n+5)))
            task.target_hits={f"robot_{k}":(next(o for o in BX[k] if o["object_id"]==i),cf) for k,(i,cf) in L.target_hits(C["case_id"]).items()}
            ch,_=pf.PathFinderAgent([]).best_chain(task,C["requester"]); o="missed"
            if ch is not None:
                ok=R.is_target(C,fr[ch[-1][0]],ch[-1][1]); prev=C["requester"]
                for k,_,_ in ch[:-1]: ok&=truth[frozenset((prev,k))]; prev=k
                o="right" if ok else "wrong"
            cnt[C["kind"],o]=cnt.get((C["kind"],o),0)+1
        print(f"  th {th:3} OLD words-first={filt=='words'}: routes {cnt} | links {true} of {made} | photo comparisons {photos}",flush=True)
if which!="sift": print("ms per pair %.0f"%(1000*T[0]/T[1]),"GPU MB",torch.cuda.max_memory_allocated()//2**20)
