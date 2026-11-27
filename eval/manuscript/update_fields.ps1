# Update every field of the manuscript in Word, in the order that gives correct lists, then save it:
#   1. all fields (SEQ caption numbers, cross-references), twice so that numbers that depend on others settle;
#   2. the List of Tables and List of Figures (TablesOfFigures), which copy the caption text, numbers included;
#   3. the Table of Contents, last, so that it carries the final page numbers.
# A single Ctrl+A, F9 can refresh a list before the captions are renumbered, which left stale numbers such as
# "Table 27" on many entries. Called by rebuild_all.sh; Word must not have the file open.
# The file is opened only once no other Word holds it (the Zotero refresh's Word may still be closing): a copy opened
# read-only cannot be saved, and saving it would wait on an invisible Save As dialog.
param([string]$Docx, [int]$WaitSeconds = 120)
$lock = Join-Path (Split-Path $Docx) ("~$" + (Split-Path $Docx -Leaf).Substring(2))
for ($i = 0; $i -lt $WaitSeconds -and (Test-Path -LiteralPath $lock); $i += 2) { Start-Sleep -Seconds 2 }
if (Test-Path -LiteralPath $lock) { Write-Output "error: the manuscript is still open in Word ($lock); fields not updated"; exit 1 }
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false, $false)
    if ($doc.ReadOnly) { Write-Output "error: opened read-only; fields not updated"; $doc.Close(0); exit 1 }
    $doc.Fields.Update() | Out-Null
    $doc.Fields.Update() | Out-Null
    foreach ($tof in $doc.TablesOfFigures) { $tof.Update() | Out-Null }
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    $doc.Repaginate()
    foreach ($tof in $doc.TablesOfFigures) { $tof.UpdatePageNumbers() | Out-Null }
    foreach ($toc in $doc.TablesOfContents) { $toc.UpdatePageNumbers() | Out-Null }
    Write-Output ("updated fields; lists: " + $doc.TablesOfFigures.Count + ", contents: " + $doc.TablesOfContents.Count)
    $doc.Save()
    $doc.Close(0)
} catch { Write-Output ("error: " + $_.Exception.Message) }
finally { if ($word.Documents.Count -eq 0) { $word.Quit() } }
