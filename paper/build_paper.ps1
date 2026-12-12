# Build the report PDF from main.tex and check the four-page limit.
#
#   .\paper\build_paper.ps1
#
# Needs pdflatex and bibtex (MiKTeX or TeX Live). On Overleaf, upload this folder and compile main.tex instead.
# The report uses the template named in the syllabus: ieeeconf.cls from
# https://ras.papercept.net/conferences/support/tex.php. The class file is in this folder.
# Writes main.pdf, a copy named ROB535_DETR_report.pdf, and ROB535_DETR_report_source.zip
# (main.tex, ieeeconf.cls, references.bib and the files in generated\ and figures\ that main.tex uses).
param([string]$Name = "main", [int]$PageLimit = 4)

$dir = $PSScriptRoot
$bin = @("$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64", "C:\Program Files\MiKTeX\miktex\bin\x64") |
    Where-Object { Test-Path -LiteralPath "$_\pdflatex.exe" } | Select-Object -First 1
if (-not $bin) {
    $found = Get-Command pdflatex -ErrorAction SilentlyContinue
    if ($found) { $bin = Split-Path $found.Source }
}
if (-not $bin) { Write-Output "pdflatex was not found. Install MiKTeX or TeX Live, or compile main.tex on Overleaf."; exit 1 }

function Invoke-Tex($tool, $arguments) {
    $output = & "$bin\$tool.exe" @arguments
    if ($LASTEXITCODE -ne 0) {
        $output | Where-Object { $_ -match '^!|^l\.\d+|Error|error message' } | Select-Object -First 15 | ForEach-Object { Write-Output "  $_" }
        Write-Output "$tool failed (exit code $LASTEXITCODE). The full log is $Name.log or $Name.blg."
        exit 1
    }
}

Push-Location $dir
try {
    $tex = @("-interaction=nonstopmode", "-halt-on-error", "$Name.tex")
    Invoke-Tex "pdflatex" $tex
    Invoke-Tex "bibtex" @($Name)
    Invoke-Tex "pdflatex" $tex
    Invoke-Tex "pdflatex" $tex

    $log = Get-Content -LiteralPath "$Name.log" -Raw
    $pages = if ($log -match 'Output written on .*?\((\d+) pages?') { [int]$Matches[1] } else { 0 }
    $aux = Get-Content -LiteralPath "$Name.aux" -Raw
    $bodyEnd = if ($aux -match '\\newlabel\{endofbody\}\{\{[^{}]*\}\{(\d+)\}') { [int]$Matches[1] } else { 0 }
    $refs = ([regex]::Matches((Get-Content -LiteralPath "$Name.bbl" -Raw), '\\bibitem')).Count

    # MiKTeX also has a different class with the name IEEEconf.cls. Windows does not tell the two names apart,
    # so without ieeeconf.cls in this folder the wrong class would be used without an error.
    $class = if ($log -match 'Document Class: ([^
]*)') { $Matches[1] } else { "not found in the log" }
    if ($class -match '^ieeeconf .*Pradeep Misra') { Write-Output "template: ieeeconf.cls ($class)" }
    else { Write-Output "WRONG TEMPLATE: the class is '$class'. ieeeconf.cls has to be in this folder." }
    Write-Output "pages in the PDF: $pages"
    Write-Output "the text ends on page $bodyEnd (limit: $PageLimit pages, not counting references)"
    $ownPage = (Get-Content -LiteralPath "$Name.tex" -Raw) -match '(?m)^\\clearpage\s*\r?\n(\\IEEEtriggeratref[^\r\n]*\r?\n)?\\bibliographystyle'
    if ($ownPage) { Write-Output "references: $refs, they start on a new page (page $($bodyEnd + 1) of $pages)" }
    else { Write-Output "references: $refs, they start right after the text on page $bodyEnd" }
    $warnings = @()
    $warnings += [regex]::Matches($log, 'LaTeX Warning: (Reference|Citation)[^\r\n]*') | ForEach-Object { $_.Value }
    $warnings += [regex]::Matches($log, 'Overfull \\hbox \(([\d.]+)pt too wide\)[^\r\n]*') |
        Where-Object { [double]$_.Groups[1].Value -gt 2 } | ForEach-Object { $_.Value }
    $warnings += [regex]::Matches($log, 'LaTeX Warning: [^\r\n]*(multiply defined|Float too large)[^\r\n]*') | ForEach-Object { $_.Value }
    if ($warnings.Count) { $warnings | Select-Object -Unique | ForEach-Object { Write-Output "  warning: $_" } } else { Write-Output "no warnings" }
    if ($bodyEnd -eq 0 -or $bodyEnd -gt $PageLimit) { Write-Output "PAGE LIMIT: the text is longer than $PageLimit pages." }
    else { Write-Output "page limit: ok" }
    Copy-Item -LiteralPath "$Name.pdf" -Destination "ROB535_DETR_report.pdf" -Force

    # The LaTeX source as one zip, to hand in with the PDF or to upload to Overleaf.
    # It holds only the files that main.tex needs.
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $dir "ROB535_DETR_report_source.zip"
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
    $files = @(Get-Item -LiteralPath "$Name.tex", "ieeeconf.cls", "references.bib") +
        @(Get-ChildItem -Path "generated\*.tex") + @(Get-ChildItem -Path "figures\*.pdf")
    $archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in $files) {
            $entry = $file.FullName.Substring($dir.Length + 1).Replace('\', '/')
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, $entry) | Out-Null
        }
    }
    finally { $archive.Dispose() }
    Write-Output "source zip: ROB535_DETR_report_source.zip ($($files.Count) files)"
}
finally { Pop-Location }
