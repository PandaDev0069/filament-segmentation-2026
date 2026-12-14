"""Gap check for small reports and representative previews skipped on initial pass."""
from targeted import *
import re
def main():
 a=read('download_manifest.csv')
 for r in a:
  if r['sha256']:known[r['sha256']]=r['destination']
 visited={(r['identifier'],r['version'],r['original_path']) for r in a if r['sha256'] or r['status']=='unavailable'}
 examples=set()
 for r in a:
  ref,v,path=r['identifier'],r['version'],r['original_path'];job=ref,v,path
  if r['status']!='skip' or job in visited:continue
  if re.search(r'preview.*\d{12}.*png$',path):
   k=ref,v,path.split('/')[-2]
   if k in examples:continue
   examples.add(k)
  elif not re.search(r'/(requested_config|best_postprocessing|best_validation_details|submission.manifest)\.json$|/results\.png$',path):continue
  visited.add(job)
  try:
   time.sleep(1.2);buf=call(fetch,*job)
   if not path.endswith('.png'):buf=clean(buf.decode(errors='replace')).encode()
   filename='audit_'+P(path).parent.name+'_'+P(path).name
   dest=A/'outputs'/ref.split('/')[1]/('v'+v)/filename
   if dest.exists():dest=dest.with_name('extra_'+dest.name)
   assert not dest.exists()
   store(ref,v,path,dest,buf,'filtered follow-up, configuration or qualitative sample')
   print(ref,v,path,len(buf),flush=True)
  except Exception as ex:
   why=error(ex);logrow(ref,v,path,'','skip' if isinstance(ex,ValueError) else 'unavailable','','over 2 MB' if isinstance(ex,ValueError) else why)
   print(ref,v,path,why,flush=True)
if __name__=='__main__':main()

