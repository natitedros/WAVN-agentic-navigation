import sys,os; A="/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2"
sys.path.insert(0,A); os.chdir(A)
import look_again_pilot as L, make_active_scenarios as M, glob, json, itertools, numpy as np, random, cv2
from referee import Referee
import torch
_t={}
def nnb(x,y):
    sim=x@y.T; v,i=sim.topk(2,1); d=(2-2*v).clamp(min=0).sqrt(); return i[:,0],d[:,0]<.8*d[:,1]
def match(a,b):
    if a>b: p,q=match(b,a); return q,p
    if (a,b) not in L._m:
        pa,da=L.feat(a); pb,db=L.feat(b); r=(np.zeros((0,2)),)*2
        if len(pa)>8 and len(pb)>8:
            for k,d in((a,da),(b,db)):
                if k not in _t: _t[k]=torch.tensor(d).cuda()
            f,fo=nnb(_t[a],_t[b]); g,go=nnb(_t[b],_t[a]); i=torch.arange(len(f),device="cuda")
            ok=(fo&go[f]&(g[f]==i)).cpu().numpy(); j=f.cpu().numpy(); I=np.where(ok)[0]
            if len(I)>=8:
                P,Q=pa[I],pb[j[I]]
                try: F,m=cv2.findFundamentalMat(P,Q,cv2.USAC_MAGSAC,1.5,.999,5000)
                except cv2.error: m=None; print("no geometry",a,b,len(I))   # OpenCV found no valid model
                if m is not None: m=m.ravel()>0; r=(P[m],Q[m])
        L._m[a,b]=r
    return L._m[a,b]
_cpu=L.match; L.match=match
R=L.R; pf=L.pf
CASES={c["case_id"]:c for c in (json.load(open(p)) for p in sorted(glob.glob("scenarios_active/case_*.json")))}
L.BOX={}   # boxes: answer-key detections (same detector, objects nearer than 40 m)
def run(cid):
    C=CASES[cid]; fr=C["frames"]; names=sorted(fr); B={n:L.boxes(fr[n]) for n in names}
    pos=lambda k:R.camera(k)[1]; out={}
    tr=next(n for n in names if any(o["label"]==C["target_label"] and R.is_target(C,fr[n],o) for o in B[n]))
    tobj=next(o for o in B[tr] if o["label"]==C["target_label"])
    def true_link(a,b):
        for p in L.boxes(a):
            for q in L.boxes(b):
                if R.same_object(a,p,b,q): return 9,a,p,b,q
    for mode in("sift stay","sift look again","perfect stay","perfect look again"):
        f=L.best_link if mode.startswith("sift") else true_link
        task=pf.Task(cid,C["requester"],"t"); task.reports=B; truth={}; moved=0
        for x,y in itertools.combinations(names,2):
            fx,fy=fr[x],fr[y]; l=f(fx,fy)
            if l is None and "look" in mode:
                c=[f(v,fy) for v in C["can_move_to"][x] if np.linalg.norm(pos(v)-pos(fy))>=M.KEEP_OFF_M]+[f(fx,v) for v in C["can_move_to"][y] if np.linalg.norm(pos(v)-pos(fx))>=M.KEEP_OFF_M]
                c=[z for z in c if z]; l=max(c,key=lambda z:z[0]) if c else None
            if l: n,a,p,b,q=l; truth[frozenset((x,y))]=R.same_object(a,p,b,q); task.links.append((x,p,y,q,n/(n+5)))
        task.target_hits={tr:(tobj,.9)}; ch,_=pf.PathFinderAgent([]).best_chain(task,C["requester"]); o="missed"
        if ch is not None:
            ok=True; prev=C["requester"]
            for k,_,_ in ch[:-1]: ok&=truth[frozenset((prev,k))]; prev=k
            o="right" if ok else "wrong"
        if C["group"]=="never": o="right" if o=="missed" else "wrong"
        out[mode]=(o,sum(truth.values()),len(truth))
    # independent recheck of the case
    req=fr[C["requester"]]; alone=[k for k in L.IMG if np.linalg.norm(pos(k)-pos(req))<=M.SOLO_M and any(d["object_uid"]==C["target_uid"] for d in R.detections_in[k])]
    seers=[n for n in names if any(o["label"]==C["target_label"] for o in B[n])]
    far=float(np.linalg.norm(pos(req)[:2]-np.array(C["target_xyz"])[:2]))
    L._f.clear(); L._m.clear(); _t.clear(); R._depth.clear(); R._coarse.clear()
    return cid,C["group"],out,dict(alone=alone,seers=seers==[tr],far=far,moves=[(m["robot"][6:],m["to_frame"],m["metres"]) for m in C["moves_needed"]])
def info(folder):
    from build_world_objects import find_pngs,frame_number,load_poses
    import build_world_objects as BW
    t=BW.traj_name(folder); p=load_poses(folder); dep={frame_number(x) for x in find_pngs(folder,"depth_lcam_front")}
    fs=[x for x in BW.pick_frames(sorted(find_pngs(folder,"image_lcam_front"),key=frame_number),p) if frame_number(x) in dep]
    return {"traj_dirs":[folder],"frames":[{"key":BW.frame_key(t,frame_number(x)),"traj":t,"frame":frame_number(x),"image":x} for x in fs],"detections":[]},p
def matching(name_folder):
    name,folder=name_folder; w,p=info(folder); r=Referee(w); L.IMG={f["key"]:f["image"] for f in w["frames"]}; L._f.clear(); L._m.clear(); _t.clear()
    ks=sorted(L.IMG); rng=random.Random(0); pairs=list(itertools.combinations(ks,2)); rng.shuffle(pairs); rows=[]; none=0; want=[0,0,0]
    def ov(a,b):
        o=[]
        for x,y in((a,b),(b,a)):
            P=r.world_points(x,step=8); o.append(float(r.look_up(P,y)[2].mean()) if len(P) else 0)
        return max(o)
    def angle(a,b): return float(np.degrees(np.arccos(np.clip(r.camera(a)[0][:,0]@r.camera(b)[0][:,0],-1,1))))
    for a,b in pairs:
        an=angle(a,b)
        d=np.linalg.norm(r.camera(a)[1]-r.camera(b)[1])
        if d>40 and none>=200: continue
        o=ov(a,b); 
        if o<.01:
            if none<200: none+=1; rows.append(("no overlap",len(L.match(a,b)[0])))
            continue
        if an>60 or o<.2: continue
        i=0 if o<.5 else 1 if o<.8 else 2
        if want[i]>=100: continue
        want[i]+=1; rows.append((["overlap 20-50%","overlap 50-80%","overlap 80%+"][i],len(L.match(a,b)[0])))
        if min(want)>=100 and none>=200: break
    g=[cv2.cvtColor(cv2.imread(x),cv2.COLOR_BGR2GRAY) for x in list(L.IMG.values())[::5]]
    s=f"{name}: {len(ks)} frames, path {np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1).sum():.0f} m, near-black {np.mean([(x<20).mean() for x in g]):.0%} near-white {np.mean([(x>235).mean() for x in g]):.0%}\n"
    for k in("overlap 20-50%","overlap 50-80%","overlap 80%+","no overlap"):
        v=[n for c,n in rows if c==k]; s+=f"    {k:15} pairs {len(v):3}  matched (>=12 points) {sum(n>=12 for n in v)}/{len(v)}  median points {np.median(v) if v else '-'}\n"
    return s
if __name__=="__main__":
    D="../../Datasets/"
    if 1:
        res=[]
        for i,c in enumerate(CASES): res.append(run(c)); (i%10==9) and print(i+1,"cases",flush=True)
        for g in("now","move","never"):
            x=[r for r in res if r[1]==g]
            print(g,len(x),"| requester 'alone' violations",sum(bool(r[3]["alone"]) for r in x),"| only the target robot sees the kind",sum(r[3]["seers"] for r in x),"| metres to target min/median %.0f/%.0f"%(min(r[3]["far"] for r in x),np.median([r[3]["far"] for r in x])))
            for m in x[0][2]:
                c=lambda o:sum(r[2][m][0]==o for r in x); print(f"    {m:20} right {c('right')}/{len(x)} wrong {c('wrong')} missed {c('missed')} | real links {sum(r[2][m][1] for r in x)} of {sum(r[2][m][2] for r in x)}")
        mv=[r for r in res if r[1]=="move"]; print("moves needed per case",[len(r[3]["moves"]) for r in mv],"metres",sorted(m[2] for r in mv for m in r[3]["moves"]))
        json.dump(res,open("/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments/active_eval_results.json","w"),default=float); sys.stdout.flush()
        for s in map(matching,[("Neighborhood P1001",D+"ModularNeighborhood/Data_diff/P1001"),("Neighborhood P1003",D+"ModularNeighborhood/Data_diff/P1003"),("Antiquity3D P1000",D+"Antiquity3D/Antiquity3D/Data_diff/P1000")]): print(s,flush=True)
