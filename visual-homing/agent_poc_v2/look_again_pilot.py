"""
Experiment (2026-12-10): SIFT picture matching, and "move a few metres and look again".
Links come from SIFT instead of words; target confirmations come from run D's logs. No Qwen needed.
Neighbouring frames of the same trajectory stand in for a robot moving.
    python look_again_pilot.py
"""
import sys,os,itertools,json,glob,re,random,time
A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A); os.chdir(A)
import cv2
from referee import *
import path_finder as pf
cv2.setRNGSeed(0)
R=load_referee(); W=R.world; IMG={f["key"]:f["image"] for f in W["frames"]}; BOX=json.load(open("case_boxes.json"))
CASES={c["case_id"]:c for c in (json.load(open(p)) for p in sorted(glob.glob("scenarios/case_*.json")))}
sift=cv2.SIFT_create(4000,contrastThreshold=0.02); cl=cv2.createCLAHE(3.0,(8,8)); bf=cv2.BFMatcher(); _f={}; _m={}
def feat(k):
    if k not in _f:
        kp,d=sift.detectAndCompute(cl.apply(cv2.cvtColor(cv2.imread(IMG[k]),cv2.COLOR_BGR2GRAY)),None)
        d=np.sqrt(d/(d.sum(1,keepdims=True)+1e-7)); _f[k]=(np.array([p.pt for p in kp]),d.astype(np.float32))
    return _f[k]
def match(a,b):
    if a>b: p,q=match(b,a); return q,p
    if (a,b) not in _m:
        pa,da=feat(a); pb,db=feat(b)
        nn=lambda x,y:{m.queryIdx:m.trainIdx for m,n in (r for r in bf.knnMatch(x,y,k=2) if len(r)==2) if m.distance<.8*n.distance}
        f,g=nn(da,db),nn(db,da); I=[(i,j) for i,j in f.items() if g.get(j)==i]; r=(np.zeros((0,2)),)*2
        if len(I)>=8:
            P,Q=pa[[i for i,_ in I]],pb[[j for _,j in I]]; F,m=cv2.findFundamentalMat(P,Q,cv2.USAC_MAGSAC,1.5,.999,5000)
            if m is not None: m=m.ravel()>0; r=(P[m],Q[m])
        _m[a,b]=r
    return _m[a,b]
ins=lambda p,b:(p[:,0]>=b[0])&(p[:,0]<=b[2])&(p[:,1]>=b[1])&(p[:,1]<=b[3])
def boxes(k): # agent boxes for a robot's own photo, answer-key detections (same detector, objects <40 m) for extra views
    return BOX[k] if k in BOX else [{"object_id":f"{k}-x{i}","label":d["label"],"confidence":d["score"],"bbox":d["box"]} for i,d in enumerate(R.detections_in[k])]
def best_link(a,b,th=12,m=4):
    P,Q=match(a,b)
    if len(P)<th: return None
    c=[(int((ins(P,p["bbox"])&ins(Q,q["bbox"])).sum()),p,q) for p in boxes(a) for q in boxes(b) if pf.same_kind(p,q)]
    c=[x for x in c if x[0]>=m]
    if not c: return None
    n,p,q=max(c,key=lambda x:x[0]); return n,a,p,b,q
def views(k,r):
    if r==0: return [k]
    t,n=R.info[k]; pos=R.camera(k)[1]
    return [k]+[x for x in IMG if x!=k and R.info[x][0]==t and abs(R.info[x][1]-n)<120 and np.linalg.norm(R.camera(x)[1]-pos)<=r]
def target_hits(c):
    t=open(glob.glob(f"bench_logs_nbhd_context_only/**/{c}.txt",recursive=True)[0]).read()
    return {m[0]:(m[1],float(m[2])) for m in re.findall(r"robot_(\S+) confirms (\S+) is the target.*?confidence ([\d.]+)",t)}

cv2.setNumThreads(1)
pos=lambda k:R.camera(k)[1]
def case_run(c):
    C=CASES[c]; fr=C["frames"]; names=sorted(fr); out={}
    tf={f for f,_ in R.detections_of[C["target_uid"]]}
    for radius,keep_off,req_moves in ((0,0,1),(4,0,1),(8,0,1),(15,0,1),(4,5,1),(8,5,1),(15,5,1),(8,5,0),(15,5,0)):
        task=pf.Task(c,C["requester"],"t"); task.reports={n:BOX[fr[n]] for n in names}; truth={}; looks=0; meta={}
        for x,y in itertools.combinations(names,2):
            fx,fy=fr[x],fr[y]; L=best_link(fx,fy)
            if L is None and radius:
                # keep_off: ignore new viewpoints that stand next to the other robot (trivial match)
                vx=[v for v in views(fx,radius)[1:] if np.linalg.norm(pos(v)-pos(fy))>=keep_off] if req_moves or x!=C["requester"] else []
                vy=[v for v in views(fy,radius)[1:] if np.linalg.norm(pos(v)-pos(fx))>=keep_off] if req_moves or y!=C["requester"] else []
                looks+=len(vx)+len(vy)
                cand=[z for z in [best_link(v,fy) for v in vx]+[best_link(fx,v) for v in vy] if z]
                L=max(cand,key=lambda z:z[0]) if cand else None
            if L:
                n,a,p,b,q=L; truth[frozenset((x,y))]=R.same_object(a,p,b,q); task.links.append((x,p,y,q,n/(n+5)))
        task.target_hits={f"robot_{k}":(next(o for o in BOX[k] if o["object_id"]==i),cf) for k,(i,cf) in target_hits(c).items()}
        chain,_=pf.PathFinderAgent([]).best_chain(task,C["requester"]); o="missed"
        if chain is not None:
            ok=R.is_target(C,fr[chain[-1][0]],chain[-1][1]); prev=C["requester"]
            for k,_,_ in chain[:-1]: ok&=truth[frozenset((prev,k))]; prev=k
            o="right" if ok else "wrong"
        out[radius,keep_off,req_moves]=(o,sum(truth.values()),len(truth),looks)
    rq=fr[C["requester"]]; see={r:any(v in tf for v in views(rq,r)) for r in (4,8,15)}
    sep=min(np.linalg.norm(pos(a)-pos(b)) for a,b in itertools.combinations(fr.values(),2))
    _f.clear(); _m.clear(); R._depth.clear(); R._coarse.clear()
    return c,out,see,float(sep)
if __name__=="__main__":
    from multiprocessing import get_context
    with get_context("spawn").Pool(10) as p:
        res=[]
        for r in p.imap_unordered(case_run,list(CASES),chunksize=1): res.append(r); print(len(res),r[0],flush=True)
    res.sort(key=lambda r:r[0])
    P=lambda c:CASES[c]["kind"]=="positive"
    for m in res[0][1]:
        g=lambda o,pp:sum(r[1][m][0]==o and P(r[0])==pp for r in res)
        print("radius %2d m, stay >=%d m from other robot, requester moves %d:"%m,f"real links {sum(r[1][m][1] for r in res)}/{sum(r[1][m][2] for r in res)} | right {g('right',True)}/20 wrong {g('wrong',True)} missed {g('missed',True)} | false {g('right',False)+g('wrong',False)}/10 | extra view comparisons {sum(r[1][m][3] for r in res)}")
        print("    right:",[r[0][5:] for r in res if r[1][m][0]=="right"])
    for r in (4,8,15): print("requester could see target itself after moving",r,[x[0][5:] for x in res if P(x[0]) and x[2][r]])
    print("target unconfirmed cases still missed: 001,003,010")
