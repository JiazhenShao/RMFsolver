import json,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from fresh import work,tasks,OUT

if __name__=='__main__':
    base=next(t for t in tasks() if t['id']=='lowT-0-26')
    runs=[dict(base,id='cold-refine-'+name,options=options) for name,options in (
        ('mesh',dict(n_mesh=600)),('tolerance',dict(tol_bvp=2e-5)),
        ('path',dict(path_rtol=1e-8)),('tail',dict(tail_eps=1e-9)),
        ('compact',dict(kappa_factor=2)),
        ('tight-moderate-path',dict(n_mesh=600,tol_bvp=2e-5,path_rtol=2e-7,tail_eps=1e-9)))]
    rows=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(work,t) for t in runs]):
            row=future.result();rows.append(row)
            (OUT/'refine.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps({k:row.get(k) for k in ('id','success','solution_method','speed_m_s','saved_relative_difference','acceptance_rejection','exception','seconds')}),flush=True)
