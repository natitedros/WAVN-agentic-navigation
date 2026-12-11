"""Fresh cases (new seed, none shared with scenarios_active), the user's own match_photos.py, limit fixed at 62."""
import os,sys,glob,json,itertools; sys.path.insert(0,"/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments")
A=os.getcwd(); OUT="/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments/fresh_cases"; os.makedirs(OUT,exist_ok=True)
sys.argv=["x","sift"]
sys.path.insert(0,A); import make_active_scenarios as M
if not glob.glob(OUT+"/case_*.json"): M.SEED=2026; M.OUT_DIR=OUT; M.main()
src=open("/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2/experiments/place.py").read(); src=src[:src.index("BX=json.load")]
exec(src)
import match_photos as mp
cache={}
def user_match(a,b):
    if a>b: p,q=user_match(b,a); return q,p
    if (a,b) not in cache:
        P,Q=mp.find_matches(L.IMG[a],L.IMG[b]); r=(np.zeros((0,2)),)*2
        if len(P)>=8:
            try: F,m=cv2.findFundamentalMat(P,Q,cv2.USAC_MAGSAC,1.5,.999,5000)
            except cv2.error: m=None
            if m is not None: m=m.ravel()>0; r=(P[m],Q[m])
        cache[a,b]=r
    return cache[a,b]
L.match=user_match
old={(c["group"],c["target_uid"],c["requester"]) for c in E.CASES.values()}; pairs={(c["requester"],c["target_uid"]) for c in E.CASES.values()}
new=[json.load(open(p)) for p in sorted(glob.glob(OUT+"/case_*.json"))]; fresh=[c for c in new if (c["requester"],c["target_uid"]) not in pairs]
print("generated",len(new),"truly fresh",len(fresh),flush=True)
# is the user's counting the same as this one?
a,b="P1003f0623","P1003f0647"; print("check",mp.count_good_points(*mp.find_matches(L.IMG[a],L.IMG[b])),len(user_match(a,b)[0]),flush=True)
for look in(0,1):
    for g in("now","move","never"):
        res=[]
        for C in fresh:
            if C["group"]!=g: continue
            L.BOX={}; tr=next((n,o) for n in C["frames"] for o in L.boxes(C["frames"][n]) if o["label"]==C["target_label"] and R.is_target(C,C["frames"][n],o)); res.append(solve(C,mp.MIN_POINTS,look,{tr[0]:(tr[1],.9)}))
        n=len(res); r=sum(x[0]=="right" for x in res); w=sum(x[0]=="wrong" for x in res); m=n-r-w
        print(f"{g:6} {'look again' if look else 'stay':11} cases {n} right {m if g=='never' else r} wrong {r+w if g=='never' else w} missed {0 if g=='never' else m} | links {sum(x[1] for x in res)} of {sum(x[2] for x in res)} | comparisons {sum(x[3] for x in res)}",flush=True)
