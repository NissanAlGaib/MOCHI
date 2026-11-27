# Update every field of the manuscript in Word, in the order that gives correct lists, then save it:
#   1. all fields (SEQ caption numbers, cross-references), twice so that numbers that depend on others settle;
#   2. the List of Tables and List of Figures (TablesOfFigures), which copy the caption text, numbers included;
#   3. the Table of Contents, last, so that it carries the final page numbers.
# A single Ctrl+A, F9 can refresh a list before the captions are renumbered, which left stale numbers such as
# "Table 27" on many entries. Called by rebuild_all.sh; Word must not have the file open.
param([string]$Docx)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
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
