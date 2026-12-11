"""Words as a cheap first filter (30 original cases, run D's words) and message sizes."""
import sys,os,json,glob,re,itertools,io; A="/run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing/agent_poc_v2"
sys.path.insert(0,A); os.chdir(A)
from referee import *; import path_finder as pf, matching
from PIL import Image
R=load_referee(); B=json.load(open("case_boxes.json")); img={f["key"]:f["image"] for f in R.world["frames"]}
st={k:[0,0] for k in("all pairs","same kind of object","colour+material agree (today's rule)")}; W=[];P=[];C=[]
for p in sorted(glob.glob("scenarios/case_*.json")):
    c=json.load(open(p)); t=open(glob.glob(f"bench_logs_nbhd_context_only/**/{c['case_id']}.txt",recursive=True)[0]).read(); O={}
    for n,k in c["frames"].items():
        d=re.findall(r'"([^"]*)"',re.search(rf"{n} -> path_finder observation_report\s+(.*)",t)[1]); O[n]=[]
        for o,x in zip(B[k],d):
            pre,_,post=x.partition(" made of "); O[n].append({**o,"description":x,"attributes":{"color":pre[:-len(o["label"])].strip() or None,"material":post or None}})
        W.append(len(json.dumps([{a:o[a] for a in("label","attributes","confidence","bbox")} for o in O[n]])))
        im=Image.open(img[k]).convert("RGB"); b=io.BytesIO(); im.save(b,"JPEG"); P.append(len(b.getvalue()))
        for o in O[n]: b=io.BytesIO(); im.crop(o["bbox"]).save(b,"JPEG"); C.append(len(b.getvalue()))
    for x,y in itertools.combinations(O,2):
        real=any(R.same_object(c["frames"][x],a,c["frames"][y],b) for a in O[x] for b in O[y])
        kind=any(pf.same_kind(a,b) for a in O[x] for b in O[y]); full=any(pf.same_kind(a,b) and matching.object_similarity(a,b)>=1 for a in O[x] for b in O[y])
        for k,v in zip(st,(True,kind,full)):
            if v: st[k][0]+=1; st[k][1]+=real
for k,v in st.items(): print(f"{k:40} photo checks {v[0]:3}  truly linkable robot pairs kept {v[1]}")
print("bytes per robot: words %.0f, full photo %.0f | one object crop %.0f"%(np.mean(W),np.mean(P),np.mean(C)))
