"""Fetch key known paths behind dense caches using the versioned file endpoint."""
from recover import *
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
def fetch(ref,v,path):
 q=ApiDownloadKernelOutputRequest();q.owner_slug,q.kernel_slug=ref.split('/');q.version_number=int(v);q.file_path=path
 with api.build_kaggle_client() as k:
  with k.kernels.kernels_api_client.download_kernel_output(q) as a:
   a.raise_for_status()
   n=int(a.headers.get('Content-Length',-1))
   if n>2000000:raise ValueError('large output')
   data=a.content
   if len(data)>2000000:raise ValueError('large output')
   return data
def main():
 seen=set();prefix={};jobs=set()
 for r in read('download_manifest.csv'):
  ref,v,path=r['identifier'],r['version'],r['original_path']
  if r['status']=='unavailable':seen.add((ref,v,path))
  if r['sha256']:known[r['sha256']]=r['destination'];seen.add((ref,v,path))
  if '/' in path:
   folder=path.split('/')[0]
   if folder.startswith(('filament_instance_balanced_v3_','kaggle_native_hybrid_')) and ref.endswith(('solar-filament-notebook','filament-v3-warm-start-pilot')) and (A/'outputs'/ref.split('/')[1]/('v'+v)/'receipt.json').exists():
    for f in ['report_metrics.json','report_by_image.json','selected_pipeline.json','submission_audit.json','config.json','dense_selection.json']:
     jobs.add((ref,v,folder+'/'+f))
   if folder.startswith('solar_yolo_sam_t4x2_full') and ref.endswith('solar-filament-yolo-sam'):
    for f in ['validation_summary.json','validation_per_annotator.csv','sam_history.csv','selected_postprocessing.json','submission.csv']:
     jobs.add((ref,v,folder+'/'+f))
 for slug,v,pre,files in [('solar-filament-unet-pq','7','filament_full/','results_summary.json logs/history.csv best_postprocessing.json submission.csv runtime_report.json'),('solar-filament-u-net','9','','solar_filament_unet_submission.csv unet_outputs/training_history.csv unet_outputs/runtime_report.json'),('solar-filament-yolo26-full-res-0-36','6','preprocessing_clahe_union/','solar_filament_yolo26s_submission.csv solar_filament_yolo26s_validation_metrics.csv')]:
  for f in files.split():jobs.add(('pandadev0069/'+slug,v,pre+f))
 for r in read('download_manifest.csv'):
  ref,v,path=r['identifier'],r['version'],r['original_path']
  if ref.endswith('/solar-filament-0-33') and '/' in path and path.startswith(('preprocessing','solar_multi')):
   prefix[ref,v]=path.split('/')[0]
   if v=='12' and re.search(r'(run_config|report|model_description|preprocessing_config|selected_pipeline|submission_audit|calibration_mode|training_history|results\.csv|gpu_utilization_summary|timings)',path):jobs.add((ref,v,path))
 for (ref,v),pre in prefix.items():
  for file in ['report_metrics.csv','report_per_annotator.csv','selected_pipeline.json','submission_audit.json']:
   jobs.add((ref,v,pre+'/'+file))
 jobs.add(('pandadev0069/solar-filament-0-33','9',prefix['pandadev0069/solar-filament-0-33','9']+'/submission.csv'))
 for ref,v,path in sorted(jobs-seen,key=lambda x:(-int(x[1]),x[2])):
  dest=A/'outputs'/ref.split('/')[1]/f'v{v}'/P(path).name
  if dest.exists():dest=dest.with_name('nested_'+dest.name)
  time.sleep(.8)
  try:
   data=call(fetch,ref,v,path)
   if dest.suffix!='.png':data=clean(data.decode(errors='replace')).encode()
   store(ref,v,path,dest,data,'versioned evaluation beyond cache')
  except Exception as e:logrow(ref,v,path,'','unavailable','',error(e))
if __name__=='__main__':main()


