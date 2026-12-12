"""Secondary, pre-test registered evaluation of the already saved final weights.
Does not add training, change primary checkpoint selection, or generate data.
"""
import argparse
from pathlib import Path
import shutil
import time
import numpy as np
from scripts.agent_workflow import digest,read_json,write_json,require
from scripts.benchmark_ticket_routing import CORRECT_DESK,write_csv
from scripts.chapter4 import scheme_d_gru_cppo_v2 as s, scheme_d_gru_cppo_v1 as v1, verify_scheme_d_gru_cppo_v1 as check
from scripts import office_scheme_d_hybrid_v6 as v6


def run(folder):
    s.gate(folder,2);p=folder/'stage3';plan=read_json(folder/'terminal_protocol.json');require(plan['registered_before_test'] and plan['training_steps_added']==0,'Terminal diagnostic not predeclared')
    out=p/'terminal_diagnostic';out.mkdir();shutil.copyfile(folder/'terminal_protocol.json',out/'protocol.json');rawdir=out/'raw';rawdir.mkdir()
    data=v1.arrays(p/'test_trajectories_and_masks.npz');cats,req,sw,masks=v1.test_bank(data);offs=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))];_,_,signals,labels,_,_=v1.inputs();old=v1.arrays(v1.ARCH/'fresh_test.npz');oc,orq,osw=old['category'],old['required'],old['switched'];metrics=[];ret=[];ret_raw={};files={}
    for pair in s.PAIRS:
        for obs in s.OBS:
            refs={};masked={}
            for j,mode in enumerate(s.MODES):
                file=s.fit_dir(folder/'stage2',pair[0],obs,mode)/'final.pt';model,meta=s.reload_model(file,pair,obs,mode,signals,labels);require(meta['update']==400,'Not final model');files[str(file)]=digest(file);f=s.view(model);ref=v1.reference(f,cats,req)
                if j==0:refs={k:np.empty((3,*cats.shape),dtype=v.dtype) for k,v in ref.items()};masked={k:np.empty((3,int(offs[-1])),dtype=v.dtype) for k,v in ref.items()}
                for k,v in ref.items():refs[k][j]=v
                for i,(case,mask) in enumerate(zip(s.SCENARIOS,masks,strict=True)):
                    tr=v1.simulate(f,cats,req,mask,obs,'task_gru',ref,model.gru);sl=slice(offs[i],offs[i+1])
                    for k in v1.FIELDS:masked[k][j,sl]=tr[k][mask]
                    identity={'seed':pair[0],'path':pair[1],'observation':obs,'scenario':case.key,'mode':case.mode,'rate':case.rate,'block':case.block,'missing_n':int(mask.sum()),'test_n':mask.size,'method':mode}
                    metrics.extend(v1.measure(identity,cats,req,sw,mask,tr))
                oldref=v1.reference(f,oc,orq);ret.append(next(v1.measure({'seed':pair[0],'path':pair[1],'observation':obs,'method':mode},oc,orq,osw,np.zeros_like(oc,bool),oldref)))
                key=f'{pair[0]}_{obs}_{mode}';ret_raw[key+'_route']=f.route;ret_raw[key+'_fraction']=f.fraction
            np.savez_compressed(rawdir/f'seed-{pair[0]}-{obs}.npz',methods=np.array(s.MODES),offsets=offs,**{'ref_'+k:v for k,v in refs.items()},**{'missing_'+k:v for k,v in masked.items()});print(f'Terminal diagnostic {pair[0]}/{obs}',flush=True)
            s.budget()
    write_csv(out/'metrics.csv',metrics);write_csv(out/'v7_retention.csv',ret);np.savez_compressed(out/'v7_retention_actions.npz',**ret_raw)
    write_json(out/'input_fingerprints.json',{'final_checkpoints':files,'test_data_sha256':digest(p/'test_trajectories_and_masks.npz'),'selection':'diagnostic only; selected checkpoints not changed'})


def verify(folder):
    s.gate(folder,2);p=folder/'stage3';out=p/'terminal_diagnostic';proof=read_json(out/'input_fingerprints.json');require(digest(p/'test_trajectories_and_masks.npz')==proof['test_data_sha256'],'Different test data');require(digest(out/'protocol.json')==digest(folder/'terminal_protocol.json'),'Terminal protocol changed')
    for name,h in proof['final_checkpoints'].items():require(digest(Path(name))==h,'Terminal model changed')
    require(len(proof['final_checkpoints'])==30,'Final checkpoint coverage wrong');data=v1.arrays(p/'test_trajectories_and_masks.npz');cats,req,sw,masks=v1.test_bank(data);offs=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))];_,_,signals,labels,_,_=v1.inputs();old=v1.arrays(v1.ARCH/'fresh_test.npz');oc,orq,osw=old['category'],old['required'],old['switched'];oldraw=v1.arrays(out/'v7_retention_actions.npz')
    lookup={(int(r['seed']),r['observation'],r['method'],r['scenario'],r['subset']):r for r in s.rows(out/'metrics.csv')};rrows={(int(r['seed']),r['observation'],r['method']):r for r in s.rows(out/'v7_retention.csv')};count=0;decisions=0
    for pair in s.PAIRS:
        for obs in s.OBS:
            raw=v1.arrays(out/'raw'/f'seed-{pair[0]}-{obs}.npz');np.testing.assert_array_equal(raw['offsets'],offs);require(tuple(raw['methods'])==s.MODES,'Missing terminal method')
            for j,mode in enumerate(s.MODES):
                model,_=s.reload_model(s.fit_dir(folder/'stage2',pair[0],obs,mode)/'final.pt',pair,obs,mode,signals,labels);f=s.view(model)
                ref={'action':f.route[cats].astype(np.uint8),'fraction':f.fraction[cats],'state_pred':cats.astype(np.uint8),'mse':np.zeros(cats.shape,np.float32),'p_correct':f.policy.probabilities[cats,CORRECT_DESK[cats]]};ref['reward']=check.score(cats,req,ref['action'],ref['fraction'])[-1]
                for k,v in ref.items():np.testing.assert_array_equal(v,raw['ref_'+k][j])
                for i,(case,mask) in enumerate(zip(s.SCENARIOS,masks,strict=True)):
                    trace={k:v.copy() for k,v in ref.items()};sl=slice(offs[i],offs[i+1])
                    if mask.any():
                        pred=check.infer(f,cats,mask,obs,'task_gru',model=model.gru)
                        for k,v in pred.items():np.testing.assert_array_equal(v,raw['missing_'+k][j,sl])
                    for k in v1.FIELDS:trace[k][mask]=raw['missing_'+k][j,sl]
                    for subset,sel in v1.scopes(mask,sw).items():
                        if sel.any():row=lookup.pop((pair[0],obs,mode,case.key,subset));check.validate_measurement(row,cats,req,mask,sw,trace);count+=1
                    decisions+=mask.size
                key=f'{pair[0]}_{obs}_{mode}';np.testing.assert_array_equal(oldraw[key+'_route'],f.route);np.testing.assert_array_equal(oldraw[key+'_fraction'],f.fraction);ref=v1.reference(f,oc,orq);check.validate_measurement(rrows[pair[0],obs,mode],oc,orq,np.zeros_like(oc,bool),osw,ref)
    require(not lookup and len(rrows)==30,'Incomplete terminal verification');write_json(out/'terminal_verification.json',{'verdict':'PASS','native_independent_agent':False,'metric_rows':count,'evaluation_decisions':decisions,'training_steps_added':0,'subjects':s.subjects(out),'code_sha256':digest(Path(__file__)),'diagnostic_only':True});print(f'Terminal diagnostic PASS: {decisions} decisions; no new training.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','verify'));p.add_argument('run',type=Path);a=p.parse_args();v6.v5.v4.setup_torch();globals()[a.action](a.run)
if __name__=='__main__':main()
