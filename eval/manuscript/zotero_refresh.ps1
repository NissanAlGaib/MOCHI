# Zotero > Refresh through Word: renumbers every citation in first-cited order and rebuilds the reference list.
# Needs Word with the Zotero add-in and the Zotero app running. Called by rebuild_all.sh.
param([string]$Docx, [int]$WaitSeconds = 240)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    $doc.Activate()
    $before = $doc.Content.Text
    $word.Run("ZoteroRefresh")
    $changedAt = $null
    for ($i = 0; $i -lt $WaitSeconds; $i += 5) {
        Start-Sleep -Seconds 5
        $now = $doc.Content.Text
        if ($now -ne $before) { $changedAt = $i; $before = $now }
        elseif ($changedAt -ne $null -and $i - $changedAt -ge 20) { break }
    }
    Write-Output "last change at ~$changedAt s"
    $doc.Save()
    $doc.Close(0)
} catch { Write-Output ("error: " + $_.Exception.Message) }
finally { if ($word.Documents.Count -eq 0) { $word.Quit() } }
