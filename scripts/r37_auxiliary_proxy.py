"""R37 auxiliary QA-reference retrieval; no clinical correctness inference."""
import collections, hashlib, json, math, re, sys, urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

PIN="577bd37b96c02d1833b2c9eed2de9f96964e96cb"
PREFIX="https://raw.githubusercontent.com/abachaa/MedQuAD/"+PIN+"/"
RIGHTS="https://www.cancer.gov/policies/copyright-reuse"
EXCEPTION=re.compile(r"copyright|all rights reserved|used (?:with|by) permission|reprinted with permission|reproduced with permission|licensed from|©",re.I)
def gate(ok,msg):
    if not ok: raise ValueError(msg)
def norm(s):
    return " ".join((s or "").casefold().split())
def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def validate_manifest(m):
    gate(set(m)=={"revision","files"} and m["revision"]==PIN,"MANIFEST_REV")
    fs=m["files"]
    gate(len(fs)==116 and sum(x["size"] for x in fs)==3008914,"MANIFEST_COUNTS")
    gate(len({x["path"] for x in fs})==116 and all(set(x)=={"path","sha","size"} and re.fullmatch(r"1_CancerGov_QA/[0-9_]+\.xml",x["path"]) and re.fullmatch(r"[a-f0-9]{40}",x["sha"]) and 0<x["size"]<500000 for x in fs),"MANIFEST_FILES")
def parse(raw, name):
    gate(b"<!DOCTYPE" not in raw.upper() and b"<!ENTITY" not in raw.upper(),"XML_UNSAFE")
    root=ET.fromstring(raw)
    u=urllib.parse.urlsplit(root.get("url",""))
    if root.tag!="Document" or root.get("source")!="CancerGov" or u.scheme not in ("http","https") or u.netloc not in ("www.cancer.gov","cancer.gov") or not u.path.startswith("/") or u.query or u.fragment:
        return [],"source_url"
    # Conservative text-only PDQ lane. No image/media or separately restricted content.
    if not ("pdq" in u.path.lower()) or EXCEPTION.search(" ".join(root.itertext())):
        return [],"rights_exception_or_nonpdq"
    focus=norm(root.findtext("Focus"))
    cuis=sorted({norm(x.text) for x in root.findall(".//CUI") if norm(x.text)})
    if not focus:return [],"missing_focus"
    url="cancer.gov"+u.path.rstrip("/").lower()
    out=[]
    for i, pair in enumerate(root.findall("./QAPairs/QAPair")):
        q=pair.find("Question");a=pair.find("Answer")
        if q is None or a is None or list(q) or list(a):continue
        question=norm(q.text);answer=norm(a.text)
        if len(question)<8 or len(answer)<30 or len(answer)>60000:continue
        out.append({"doc":name,"url":url,"focus":focus,"cuis":cuis,"q":question,"a":answer,"qid":name+":"+str(i)})
    return out, None
def acquire(manifest):
    validate_manifest(manifest)
    counts=collections.Counter();rows=[];sources=[]
    for f in manifest["files"]:
        url=PREFIX+f["path"]
        with urllib.request.urlopen(url,timeout=25) as res:
            gate(res.geturl()==url,"SOURCE_REDIRECT")
            raw=res.read(f["size"]+1)
        gate(len(raw)==f["size"] and blob(raw)==f["sha"],"SOURCE_INTEGRITY")
        sources.append(hashlib.sha256(raw).hexdigest())
        parsed,reason=parse(raw,f["path"])
        if reason:counts[reason]+=1
        else:
            counts["qualified_documents"]+=1;rows.extend(parsed)
    return rows,dict(counts),hashlib.sha256("".join(sources).encode()).hexdigest()
def partition(rows):
    # Group all source documents before exclusions, including exact QA duplicates.
    parent={x["doc"]:x["doc"] for x in rows}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    seen={}
    for x in rows:
        keys=[("url",x["url"]),("focus",x["focus"]),("q",x["q"]),("a",x["a"])]+[("cui",c) for c in x["cuis"]]
        for k in keys:
            if k in seen:
                a,b=root(x["doc"]),root(seen[k]);parent[max(a,b)]=min(a,b)
            else:seen[k]=x["doc"]
    qs=collections.defaultdict(set)
    for x in rows:qs[x["q"]].add(x["a"])
    kept=[];seenq=set()
    for x in sorted(rows,key=lambda y:y["qid"]):
        if len(qs[x["q"]])!=1 or x["q"] in seenq:continue
        seenq.add(x["q"]);kept.append(dict(x,group=root(x["doc"])))
    gs=sorted({x["group"] for x in kept},key=lambda k:hashlib.sha256(("r37-fixed:"+k).encode()).hexdigest())
    gate(len(gs)>=25,"INSUFFICIENT_GROUPS")
    n=len(gs);a=int(.6*n);b=int(.8*n)
    sets=[set(gs[:a]),set(gs[a:b]),set(gs[b:])]
    gate(min(map(len,sets))>=5,"SPLIT_GROUPS")
    return [[x for x in kept if x["group"] in s] for s in sets],len(rows)-len(kept)
def retrieve(rows):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    # Reference answer text pool, not question-to-gold identity index.
    answers=sorted({x["a"] for x in rows})
    gate(len(answers)>=20 and len(rows)>=30,"SPLIT_SIZE")
    queries=[x["q"] for x in rows]
    matrices=[]
    for args in ({"ngram_range":(1,2),"max_features":30000},{"analyzer":"char","ngram_range":(3,5),"max_features":40000}):
        v=TfidfVectorizer(**args,dtype=np.float64,sublinear_tf=True)
        A=v.fit_transform(answers);Q=v.transform(queries)
        matrices.append((Q@A.T).toarray())
    W,C=matrices
    # Fixed candidates: word similarity vs equally weighted word+character.
    M=(W+C)/2
    i0=W.argmax(axis=1);i1=M.argmax(axis=1)
    fs=[];ys=[];groups=[]
    for i,x in enumerate(rows):
        u,v=int(i0[i]),int(i1[i])
        wtop=np.sort(W[i])[-2:];mtop=np.sort(M[i])[-2:]
        fs.append([W[i,u],C[i,u],W[i,v],C[i,v],wtop[1]-wtop[0],mtop[1]-mtop[0],float(u==v),math.log1p(len(x["q"])),math.log1p(len(answers[u])),math.log1p(len(answers[v]))])
        # Gold answer only used here, not in features/ranking.
        ys.append(2*int(answers[u]==x["a"])+int(answers[v]==x["a"]));groups.append(x["group"])
    return np.array(fs),np.array(ys),groups
def fit_models(X,y):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    gate(set(y)=={0,1,2,3} and min(collections.Counter(y).values())>=3,"FIT_TRANSITION_SUPPORT")
    sc=StandardScaler().fit(X);z=sc.transform(X)
    def train(z,t):
        gate(len(set(t))>=2,"MODEL_CLASS_SUPPORT")
        return LogisticRegression(max_iter=1000,C=1,random_state=37).fit(z,t)
    old=y//2;new=y%2
    models={"old":train(z,old),"new":train(z,new),"conditional0":train(z[old==0],new[old==0]),"conditional1":train(z[old==1],new[old==1]),"joint":train(z,y),"harm":train(z,(y==2).astype(int))}
    prior=np.bincount(y,minlength=4)/len(y)
    return sc,models,prior
def predict(fitted,X):
    import numpy as np
    sc,m,prior=fitted;z=sc.transform(X)
    p=m["old"].predict_proba(z)[:,1];q=m["new"].predict_proba(z)[:,1]
    q0=m["conditional0"].predict_proba(z)[:,1];q1=m["conditional1"].predict_proba(z)[:,1]
    return {"constant":np.tile(prior,(len(X),1)),"independent":np.column_stack([(1-p)*(1-q),(1-p)*q,p*(1-q),p*q]),"conditional":np.column_stack([(1-p)*(1-q0),(1-p)*q0,p*(1-q1),p*q1]),"joint":m["joint"].predict_proba(z)},m["harm"].predict_proba(z)[:,1]
def score_models(probs,harm,y):
    import numpy as np
    from sklearn.metrics import f1_score,log_loss,brier_score_loss
    out={}
    for name,p in probs.items():
        gate(p.shape==(len(y),4) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1),"PREDICTIONS")
        out[name]={"joint_log_loss":float(log_loss(y,p,labels=[0,1,2,3])),"macro_f1":float(f1_score(y,p.argmax(axis=1),labels=[0,1,2,3],average="macro",zero_division=0)),"harm_brier":float(brier_score_loss(y==2,p[:,2]))}
    out["direct_harm"]={"harm_brier":float(brier_score_loss(y==2,harm))}
    return out
def actions(p,threshold):
    import numpy as np
    old=p[:,2]+p[:,3];new=p[:,1]+p[:,3]
    # Choose revised only when predicted repair exceeds twice predicted harm.
    rev=(p[:,1]>2*p[:,2])&(new>old)
    best=np.where(rev,new,old)
    return np.where(best>=threshold,rev.astype(int),2)
def evaluate(y,a):
    import numpy as np
    old=y//2;new=y%2
    emit=a!=2;correct=((a==0)&(old==1))|((a==1)&(new==1))
    n=len(y);clean=int(old.sum());wrong=n-clean
    h=int(((a==1)&(y==2)).sum());repair=int(((a==1)&(y==1)).sum());err=int((emit&~correct).sum())
    return {"n":n,"clean_n":clean,"wrong_n":wrong,"emitted":int(emit.sum()),"incorrect_emitted":err,"introduced_errors":h,"repaired":repair,"accepted":int((a==0).sum()),"revised":int((a==1).sum()),"abstained":int((a==2).sum()),"coverage":float(emit.mean()),"selective_risk":err/int(emit.sum()) if emit.any() else None,"introduced_error_rate":h/clean if clean else None,"repair_rate":repair/wrong if wrong else None}
def experiment(splits):
    import numpy as np
    data=[retrieve(s) for s in splits]
    fit,tune,test=data;model=fit_models(fit[0],fit[1])
    # Tune only on designated tuning groups, no test thresholds.
    tp,_=predict(model,tune[0])
    thresholds=[.5,.6,.7,.8,.9,.95]
    choices=[]
    for th in thresholds:
        a=actions(tp["joint"],th);m=evaluate(tune[1],a)
        # Exploratory utility, fixed harm cost; not a risk certificate.
        val=(m["repaired"]-2*m["introduced_errors"]-.25*m["abstained"])/m["n"]
        choices.append((val,-th,th))
    th=max(choices)[2]
    hp,hh=predict(model,test[0]);y=test[1]
    gate(len(set(y//2))==2,"HOLDOUT_DENOMINATORS")
    base={"accept_all":np.zeros(len(y),dtype=int),"revise_all":np.ones(len(y),dtype=int),"pirc_joint":actions(hp["joint"],th)}
    for name in ("constant","independent","conditional"):
        base[name+"_routing"]=actions(hp[name],th)
    # All fixed thresholds reported descriptively, not selected using holdout.
    return {"split_counts":[{"rows":len(x[1]),"groups":len(set(x[2])),"transitions":[int((x[1]==i).sum()) for i in range(4)]} for x in data],"selected_joint_threshold":th,"holdout_prediction":score_models(hp,hh,y),"holdout_routing":{k:evaluate(y,a) for k,a in base.items()},"holdout_joint_risk_coverage":[{"threshold":t,**evaluate(y,actions(hp["joint"],t))} for t in thresholds]}
def run(manifest):
    import sklearn,numpy
    rows,counts,digest=acquire(manifest)
    gate(counts.get("qualified_documents",0)>=25,"SOURCE_QUALIFICATION")
    splits,excluded=partition(rows)
    out=experiment(splits)
    return {"status":"AUXILIARY_CPU_PROXY_COMPLETE","source_revision":PIN,"source_digest":digest,"source_document_counts":counts,"parsed_pairs":len(rows),"excluded_duplicate_or_ambiguous_pairs":excluded,"source_attribution":"MedQuAD (Ben Abacha and Demner-Fushman, 2019); historical NCI CancerGov text, https://www.cancer.gov/policies/copyright-reuse; no clinical advice or endorsement","scope":"reference_answer_identity_matching_not_clinical_correctness","risk_certificate":"ASSUMPTIONS_UNVERIFIED","protected_test_read":False,"historical_data_read":False,"gpu_requested":False,"numpy":numpy.__version__,"sklearn":sklearn.__version__,**out}
def selftest():
    import numpy as np
    raw=b'<Document source="CancerGov" url="https://www.cancer.gov/types/example-pdq"><Focus>Example</Focus><QAPairs><QAPair><Question>What is example?</Question><Answer>This is a synthetic example answer for a test.</Answer></QAPair></QAPairs></Document>'
    p,e=parse(raw,"synthetic.xml");gate(len(p)==1 and e is None,"PARSER_TEST")
    gate(parse(raw.replace(b"cancer.gov",b"example.com"),"x")[1]=="source_url","URL_TEST")
    gate(parse(raw.replace(b"synthetic",b"copyright"),"x")[1]=="rights_exception_or_nonpdq","RIGHTS_TEST")
    rng=np.random.default_rng(37);X=rng.normal(size=(80,10));y=np.tile(np.arange(4),20)
    m=fit_models(X,y);p,h=predict(m,X);gate(len(score_models(p,h,y))==5,"MODEL_TEST")
    z=evaluate(np.array([0,1,2,3]),np.array([2,1,1,0]));gate(z["repaired"]==1 and z["introduced_errors"]==1 and z["emitted"]==3,"ROUTING_TEST")
    gate(evaluate(y,np.full(len(y),2))["selective_risk"] is None,"ABSTAIN_TEST")
    print("R37_SYNTHETIC_TESTS_PASS")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:selftest()
    else:raise SystemExit("controller only")
