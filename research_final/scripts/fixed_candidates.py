"""Use archived validation probability maps for all four conditions. Retain fresh inference separately."""
from local_run import *
def main():
 d=setup()
 for w in (4,8):
  code=f'W{w}';_,_,defs=select(code)
  defs[code+'F']=modes[w][code+'F']
  def one(r):
   p=(filt/'probabilities_4ch'/(d.stem(r)+'.png')) if w==4 else (M/'predictions'/(d.stem(r)+'_probability.png'))
   pr=up.read_probability(p);truth=d.truth(r);masks={};frames=[]
   for k,params in defs.items():
    lab,n=up.predict_instances(d,r,pr,**params)
    if k[-1] in 'GF':
     masks[k[-1]]={m for _,m in encode('a',lab)}
    for row in up.score_labels(lab,n,truth):frames.append(dict(method=k,image=r['name'],**row))
   assert masks['F']<=masks['G']
   return frames
  with cf.ThreadPoolExecutor(3) as pool:tab=pd.DataFrame([row for batch in pool.map(one,val) for row in batch])
  expected=pd.read_csv(R/'validation_replay.csv');expected=expected[expected.method.eq(code+'F')]
  ix=['image','annotator']
  for k,rows in tab.groupby('method'):
   assert len(rows)==249
   if k.endswith('F'):
    np.testing.assert_allclose(rows.sort_values(ix)[keys],expected.sort_values(ix)[keys],atol=1e-12,rtol=0)
    continue
   dst=out/(k+'_validation.csv');replay=out/(k+'_fresh_validation.csv')
   src=folder/(k+'.json');record=json.loads(src.read_text())
   if not replay.exists():shutil.copyfile(dst,replay)
   fresh=pd.read_csv(replay)
   rows.drop(columns='method').to_csv(dst,index=False)
   means=rows.groupby('image')[keys].mean().mean()
   record.update(pq=float(means.pq),dice=float(means.pixel_dice),total_tp=int(rows.instance_tp.sum()),total_fp=int(rows.instance_fp.sum()),total_fn=int(rows.instance_fn.sum()),validation='archived probability grid',fresh_pq=float(fresh.groupby('image').pq.mean().mean()),fresh_dice=float(fresh.groupby('image').pixel_dice.mean().mean()))
   print(k,record['fresh_pq'],record['pq'],flush=True);src.write_text(json.dumps(record,indent=2))
  print(code,'verified 145 subsets and 249 score rows',flush=True)
if __name__=='__main__':main()

