# Run from the workspace root after retrieving all scores. No training or submissions.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8='1'
$venv = '.\.venv\Scripts\python.exe'
$project = 'research_final'
$qa = 'research_final/reports/qa'
$eng = 'research_presentation/revision_20261214/qa'
function Invoke-PublicationStep {
    param([string]$Interpreter,[string]$File,[string]$Log,[string[]]$Options=@())
    Write-Output "$(Get-Date -Format HH:mm:ss) $File $Options"
    & $Interpreter "$project/scripts/$File.py" @Options *> $Log
    if($LASTEXITCODE -ne 0){
        Get-Content -LiteralPath $Log -Tail 12
        throw "Failed $File"
    }
}
Invoke-PublicationStep $venv 'integrate' "$qa/integrate.log"
Invoke-PublicationStep 'python' 'publish_scores' "$qa/score_text.log"
Invoke-PublicationStep 'python' 'slides' "$qa/slides.log"
Invoke-PublicationStep 'python' 'english_deck' "$eng/deck.log"
Invoke-PublicationStep 'python' 'powerpoint' "$qa/render_final.log" @('static')
Invoke-PublicationStep 'python' 'contact' "$qa/contact.log" @('reports/qa/slides','520','295','2','3')
Invoke-PublicationStep 'python' 'paper' "$qa/paper_check.log"
Invoke-PublicationStep 'python' 'contact' "$qa/paper_sheets.log" @('reports/qa/paper','420','595','3','2')
Invoke-PublicationStep $venv 'english_voice' "$eng/voice_final.log"
Invoke-PublicationStep 'python' 'powerpoint' "$eng/render_final.log" @('english','static','narrated')
Invoke-PublicationStep 'python' 'contact' "$eng/contact.log" @('../research_presentation/revision_20261214/qa/slides','520','295','2','3')
Invoke-PublicationStep $venv 'english_check' "$eng/asr_final.log"
Invoke-PublicationStep 'python' 'english_audit' "$eng/media.log"
Invoke-PublicationStep 'python' 'voice' "$qa/voice_final.log"
Invoke-PublicationStep 'python' 'pace' "$qa/pace_final.log"
Invoke-PublicationStep $venv 'check_audio' "$qa/asr_final.log"
Invoke-PublicationStep 'python' 'powerpoint' "$qa/narrated_final.log" @('narrated')
Invoke-PublicationStep 'python' 'video' "$qa/video_final.log"
Invoke-PublicationStep 'python' 'media_audit' "$qa/media_final.log"

