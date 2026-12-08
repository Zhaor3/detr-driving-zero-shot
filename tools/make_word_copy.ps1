# Make a Word copy (.docx) and a PDF copy of a Markdown file in the final_project folder.
#
# Run from the final_project folder in PowerShell:
#     .\tools\make_word_copy.ps1                      (BDD100K_results.md)
#     .\tools\make_word_copy.ps1 -Name TEAM_SUMMARY   (TEAM_SUMMARY.md)
#
# It needs Microsoft Word on this computer and takes about 10 seconds.
#   Step 1  md_to_word_html.py turns the Markdown into HTML.
#   Step 2  Word (hidden) opens the HTML, puts the pictures inside the document and
#           saves it as .docx.
#   Step 3  Word opens that .docx again, fixes the tables and headings, saves it and
#           also writes a .pdf.
# Steps 2 and 3 are separate on purpose: formatting the tables right after opening the
# HTML made Word stall for many minutes. On the saved .docx it takes a second.
#
# Word works in a new temporary folder every time. If a run is ever stopped half way,
# the hidden Word leaves a lock file behind, and with a fixed file name the next run
# would wait on that lock.

param([string]$Name = "BDD100K_results")    # file name without .md

$ErrorActionPreference = "Stop"

# The paths are built as plain strings ("$a\b"), not with Join-Path. Word's SaveAs2 stalled
# when it was given a path that came out of Join-Path, and worked with a plain string.
$root = "$(Split-Path -Parent $PSScriptRoot)"
$md   = "$root\$Name.md"
$docx = "$root\$Name.docx"
$pdf  = "$root\$Name.pdf"
if (-not (Test-Path -LiteralPath $md)) { throw "there is no $md" }

$work = "$env:TEMP\bdd_word_copy_" + [guid]::NewGuid().ToString("N").Substring(0, 8)
New-Item -ItemType Directory -Path $work | Out-Null
$html    = "$work\writeup.html"
$tmpDocx = "$work\writeup_word.docx"
$tmpPdf  = "$work\writeup_word.pdf"

$clock = [Diagnostics.Stopwatch]::StartNew()
function Say($text) { Write-Host ("{0,5:N1} s  {1}" -f $clock.Elapsed.TotalSeconds, $text) }

& (Join-Path $root ".venv\Scripts\python.exe") -I (Join-Path $PSScriptRoot "md_to_word_html.py") $md $html | Out-Null
if ($LASTEXITCODE -ne 0) { throw "could not make the HTML file" }
Say "made the HTML"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$word.ScreenUpdating = $false
try {
    # ---- step 2: HTML -> .docx with the pictures inside
    # Open(FileName, ConfirmConversions, ReadOnly, AddToRecentFiles)
    $doc = $word.Documents.Open($html, $false, $true, $false)
    Say ("Word opened the HTML, pictures: " + $doc.InlineShapes.Count)
    for ($i = $doc.InlineShapes.Count; $i -ge 1; $i--) {
        $link = $doc.InlineShapes.Item($i).LinkFormat
        if ($link -ne $null) {
            $link.SavePictureWithDocument = $true      # not a link to a file on this computer
            $link.BreakLink()
        }
    }
    Say "pictures are inside the document"
    $doc.SaveAs2($tmpDocx, 16)                          # 16 = normal .docx
    $doc.Close(0)
    Say "saved the .docx with pictures"

    # ---- step 3: tables and headings, then save again and write the PDF
    $doc = $word.Documents.Open($tmpDocx, $false, $false, $false)
    foreach ($table in $doc.Tables) {
        $table.AllowAutoFit = $false                    # fixed column widths (safer in Google Docs)
        $table.Rows.AllowBreakAcrossPages = 0
        $table.Range.ParagraphFormat.KeepWithNext = -1  # keep the table on one page
        $table.Rows.Last.Range.ParagraphFormat.KeepWithNext = 0
    }
    foreach ($style in -2, -3, -4) {                    # Heading 1, 2, 3 stay with the text below
        $doc.Styles.Item($style).ParagraphFormat.KeepWithNext = -1
    }
    $doc.Save()
    $doc.ExportAsFixedFormat($tmpPdf, 17)               # 17 = PDF
    Say ("formatted, pages: " + $doc.ComputeStatistics(2))
    $doc.Close(0)

    Copy-Item -LiteralPath $tmpDocx -Destination $docx -Force
    Copy-Item -LiteralPath $tmpPdf -Destination $pdf -Force
    Say "wrote $docx"
    Say "wrote $pdf"
}
finally {
    if ($word.Documents.Count -eq 0) { $word.Quit() }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
