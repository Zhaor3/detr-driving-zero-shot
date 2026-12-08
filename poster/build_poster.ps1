<#
Build the poster PowerPoint file from poster_spec.json (written by make_poster_content.py).

Usage:   .\build_poster.ps1
Needs Microsoft PowerPoint. Writes ROB535_DETR_poster.pptx, .pdf and _preview.png next to the spec.

The blocks of each column are placed one under the other. PowerPoint reports how tall each
text box and table is, so nothing overlaps. Space that is left over at the bottom of a column
is spread between its sections. The script prints how full each column is.
#>
param(
    [string]$Spec = "$PSScriptRoot\poster_spec.json",
    [string]$Name = "ROB535_DETR_poster"
)
$ErrorActionPreference = "Stop"

$Doc = [System.IO.File]::ReadAllText($Spec, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
$dir = [string](Split-Path -Parent ([string](Resolve-Path -LiteralPath $Spec)))

function U($v) { return [double]$v * 72.0 }          # inches to points
function Rgb([string]$hex) {
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    return [int]($r + 256 * $g + 65536 * $b)
}
$Pal = @{}
foreach ($p in $Doc.colors.PSObject.Properties) { $Pal[$p.Name] = Rgb $p.Value }
$font = [string]$Doc.font
$warnings = New-Object System.Collections.ArrayList
$logFile = "$dir\build_log.txt"
[System.IO.File]::WriteAllText($logFile, "")
function Log([string]$m) { [System.IO.File]::AppendAllText($logFile, $m + "`r`n") }

$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Add(0)
$pageW = U $Doc.page.w
$pageH = U $Doc.page.h
$pres.PageSetup.SlideWidth = $pageW
$pres.PageSetup.SlideHeight = $pageH
$slide = $pres.Slides.Add(1, 12)
$shapes = $slide.Shapes
# If anything fails, write down where and close the hidden PowerPoint again.
trap {
    Log ("ERROR: " + $_.Exception.Message + " (line " + $_.InvocationInfo.ScriptLineNumber + ")")
    try { $pres.Saved = -1; $pres.Close() } catch {}
    try { if (($ppt.Presentations.Count -eq 0) -and ($ppt.Visible -eq 0)) { $ppt.Quit() } } catch {}
    break
}
Log "slide ready"

# ---------------------------------------------------------------- small helpers
function Add-Rect($x, $y, $w, $h, $fill, $line, $lineW) {
    $s = $shapes.AddShape(1, [double]$x, [double]$y, [double]$w, [double]$h)
    $s.Fill.Solid()
    $s.Fill.ForeColor.RGB = $fill
    if ($null -eq $line) { $s.Line.Visible = 0 } else { $s.Line.Visible = -1; $s.Line.ForeColor.RGB = $line; $s.Line.Weight = $lineW }
    $s.Shadow.Visible = 0
    return $s
}

# Text with **bold** marks. Paragraphs are separated by a carriage return.
function Set-Paragraphs($shape, [string[]]$paras, $size, $color, [bool]$bullets, $align, [bool]$boldAll, $spaceAfter) {
    $tr = $shape.TextFrame.TextRange
    $sb = New-Object System.Text.StringBuilder
    $bold = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt $paras.Count; $i++) {
        if ($i -gt 0) { [void]$sb.Append("`r") }
        $parts = $paras[$i] -split '\*\*'
        for ($k = 0; $k -lt $parts.Count; $k++) {
            if (($k % 2 -eq 1) -and ($parts[$k].Length -gt 0)) { [void]$bold.Add(@(($sb.Length + 1), $parts[$k].Length)) }
            [void]$sb.Append($parts[$k])
        }
    }
    $tr.Text = $sb.ToString()
    $tr.Font.Name = $font
    $tr.Font.Size = [double]$size
    $tr.Font.Color.RGB = $color
    if ($boldAll) { $tr.Font.Bold = -1 } else { $tr.Font.Bold = 0 }
    $tr.ParagraphFormat.Alignment = $align
    $tr.ParagraphFormat.LineRuleAfter = 0
    $tr.ParagraphFormat.SpaceAfter = [double]$spaceAfter
    foreach ($b in $bold) { $tr.Characters($b[0], $b[1]).Font.Bold = -1 }
    if ($bullets) {
        $indent = [double]$size * 0.95
        $tr.ParagraphFormat.Bullet.Visible = -1
        $tr.ParagraphFormat.Bullet.Character = 8226
        $tr.ParagraphFormat.Bullet.Font.Name = "Arial"
        $shape.TextFrame.Ruler.Levels(1).FirstMargin = 0
        $shape.TextFrame.Ruler.Levels(1).LeftMargin = $indent
    }
}

function Add-Text($x, $y, $w, [string[]]$paras, $size, $color, [bool]$bullets, $align, [bool]$boldAll, $spaceAfter) {
    $s = $shapes.AddTextbox(1, [double]$x, [double]$y, [double]$w, 40)
    $tf = $s.TextFrame
    $tf.WordWrap = -1
    $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
    $tf.AutoSize = 1
    Set-Paragraphs $s $paras $size $color $bullets $align $boldAll $spaceAfter
    return $s
}

function Add-Picture([string]$rel, $x, $y, $w, $h) {
    $path = "$dir\" + $rel.Replace("/", "\")
    $s = $shapes.AddPicture($path, 0, -1, [double]$x, [double]$y, [double]$w, [double]$h)
    $s.AlternativeText = [System.IO.Path]::GetFileNameWithoutExtension($path)
    return $s
}

# A shape with centered text inside (section headers, diagram boxes).
function Add-Box($x, $y, $w, $h, $fill, $line, $lineW, [string]$text, $size, $color, $align, [bool]$boldAll, $marginLeft) {
    $s = Add-Rect $x $y $w $h $fill $line $lineW
    $tf = $s.TextFrame
    $tf.WordWrap = -1
    $tf.AutoSize = 0
    $tf.MarginLeft = [double]$marginLeft; $tf.MarginRight = 6; $tf.MarginTop = 4; $tf.MarginBottom = 4
    $tf.VerticalAnchor = 3
    Set-Paragraphs $s @($text) $size $color $false $align $boldAll 0
    if ($tf.TextRange.BoundHeight -gt ([double]$h - 6)) { [void]$warnings.Add("text does not fit its box: " + $text.Replace("`r", " / ")) }
    return $s
}

function Add-Table($x, $y, $w, $b) {
    $rows = $b.rows
    $nr = $rows.Count
    $nc = $rows[0].Count
    $s = $shapes.AddTable($nr, $nc, [double]$x, [double]$y, [double]$w, 20 * $nr)
    $t = $s.Table
    try { $t.ApplyStyle("{2D5ABB26-0587-4C30-8999-92F81FD0307C}", $false) } catch { [void]$warnings.Add("table style not applied") }
    for ($c = 1; $c -le $nc; $c++) { $t.Columns($c).Width = [double]$w * [double]$b.widths[$c - 1] }
    for ($r = 1; $r -le $nr; $r++) {
        for ($c = 1; $c -le $nc; $c++) {
            $cell = $t.Cell($r, $c)
            $cs = $cell.Shape
            $head = ($r -eq 1)
            $al = 1
            if ($b.align[$c - 1] -eq "center") { $al = 2 }
            $col = $Pal.ink
            if ($head) { $col = $Pal.white }
            Set-Paragraphs $cs @([string]$rows[$r - 1][$c - 1]) $b.size $col $false $al $head 0
            $cs.TextFrame.MarginLeft = 12; $cs.TextFrame.MarginRight = 10
            $cs.TextFrame.MarginTop = 6; $cs.TextFrame.MarginBottom = 6
            $cs.TextFrame.VerticalAnchor = 3
            $cs.Fill.Solid()
            if ($head) { $cs.Fill.ForeColor.RGB = $Pal.navy } else { $cs.Fill.ForeColor.RGB = $Pal.white }
            $bd = $cell.Borders(3)
            $bd.Visible = -1
            $bd.ForeColor.RGB = $Pal.rule
            $bd.Weight = 1.5
        }
    }
    for ($r = 1; $r -le $nr; $r++) { $t.Rows($r).Height = 10 }
    return $s
}

# ---------------------------------------------------------------- banner and footer
$bh = U $Doc.banner.h
[void](Add-Rect 0 0 $pageW $bh $Pal.navy $null 0)
[void](Add-Rect 0 $bh $pageW (U 0.14) $Pal.maize $null 0)
$logoH = U 3.0
$logoW = $logoH * [double]$Doc.banner.logo.aspect
[void](Add-Picture $Doc.banner.logo.path (U 0.75) (($bh - $logoH) / 2) $logoW $logoH)
$tx = (U 0.75) + $logoW + (U 0.7)
$tw = $pageW - $tx - (U 0.8)
$title = Add-Text $tx (U 0.4) $tw @([string]$Doc.banner.title) 104 $Pal.white $false 1 $true 0
$authors = Add-Text $tx ($title.Top + $title.Height + (U 0.10)) $tw @([string]$Doc.banner.authors) 46 $Pal.white $false 1 $false 0
$affil = Add-Text $tx ($authors.Top + $authors.Height + (U 0.12)) $tw @([string]$Doc.banner.affil) 32 $Pal.maize $false 1 $false 0
$shift = ($bh - ($affil.Top + $affil.Height - $title.Top)) / 2 - $title.Top
foreach ($tb in @($title, $authors, $affil)) { $tb.Top = $tb.Top + $shift }
if ($title.Height -gt 160) { [void]$warnings.Add("the title needs more than one line") }

Log "banner done"
$fh = U $Doc.footer.h
$footerTop = $pageH - $fh
[void](Add-Rect 0 $footerTop $pageW $fh $Pal.footer $null 0)
[void](Add-Rect 0 $footerTop $pageW (U 0.05) $Pal.navy $null 0)
$margin = U $Doc.body.margin
$flH = U 0.56
$flW = $flH * [double]$Doc.footer.logo.aspect
[void](Add-Picture $Doc.footer.logo.path ($pageW - $margin - $flW) ($footerTop + ($fh - $flH) / 2 + 2) $flW $flH)
$ft = Add-Text $margin $footerTop ($pageW - 2 * $margin - $flW - (U 0.5)) @([string]$Doc.footer.text) 22 $Pal.gray $false 1 $false 0
$ft.Top = $footerTop + ($fh - $ft.Height) / 2 + 2

# ---------------------------------------------------------------- the three columns
$gutter = U $Doc.body.gutter
$pad = U $Doc.body.pad
$bodySize = [double]$Doc.body.size
$bodyTop = U $Doc.body.top
$bodyBottom = $footerTop - (U 0.35)
$nCols = $Doc.columns.Count
$colW = ($pageW - 2 * $margin - ($nCols - 1) * $gutter) / $nCols
$headerH = U 0.92
Log "layout numbers: $nCols columns, width $colW"

for ($ci = 0; $ci -lt $nCols; $ci++) {
    $x = $margin + $ci * ($colW + $gutter)
    $ix = $x + $pad
    $iw = $colW - 2 * $pad
    $y = $bodyTop
    $sections = New-Object System.Collections.ArrayList
    $cur = $null
    foreach ($b in $Doc.columns[$ci]) {
        Log ("column $ci block " + [string]$b.type)
        $made = @()
        switch ([string]$b.type) {
            "header" {
                if ($null -ne $cur) { $y += (U 0.26) }
                $cur = New-Object System.Collections.ArrayList
                [void]$sections.Add($cur)
                $made = @(Add-Box $x $y $colW $headerH $Pal.navy $null 0 ([string]$b.text) $Doc.body.header_size $Pal.white 1 $true (U 0.22))
                $y += $headerH + (U 0.24)
            }
            "bullets" {
                $size = $bodySize
                if ($b.size) { $size = [double]$b.size }
                $t = Add-Text $ix $y $iw $b.items $size $Pal.ink $true 1 $false 9
                $made = @($t)
                $y += $t.Height + (U 0.16)
            }
            "subhead" {
                $t = Add-Text $ix $y $iw @([string]$b.text) ($bodySize + 1) $Pal.navy $false 1 $true 0
                $made = @($t)
                $y += $t.Height + (U 0.08)
            }
            "text" {
                $size = $bodySize
                if ($b.size) { $size = [double]$b.size }
                $col = $Pal.ink
                if ($b.color -eq "gray") { $col = $Pal.gray }
                $al = 1
                if ($b.align -eq "center") { $al = 2 }
                $paras = @([string]$b.text)
                $after = 0
                if ($b.paragraphs) { $paras = $b.paragraphs; $after = 5 }
                $t = Add-Text $ix $y $iw $paras $size $col $false $al $false $after
                $made = @($t)
                $y += $t.Height + (U 0.16)
            }
            "image" {
                $w = $iw
                if ($b.width) { $w = $iw * [double]$b.width }
                $h = $w / [double]$b.aspect
                $made = @(Add-Picture $b.path ($ix + ($iw - $w) / 2) $y $w $h)
                $y += $h + (U 0.16)
            }
            "table" {
                $t = Add-Table $ix $y $iw $b
                $made = @($t)
                $y += $t.Height + (U 0.16)
            }
            "split" {
                $pw = $iw * [double]$b.frac
                $ph = $pw / [double]$b.image.aspect
                $pic = Add-Picture $b.image.path $ix $y $pw $ph
                $gapX = U 0.35
                $t = Add-Text ($ix + $pw + $gapX) $y ($iw - $pw - $gapX) $b.items $b.size $Pal.ink $true 1 $false 9
                $h = [Math]::Max($ph, $t.Height)
                $t.Top = $y + ($h - $t.Height) / 2
                $pic.Top = $y + ($h - $ph) / 2
                $made = @($pic, $t)
                $y += $h + (U 0.16)
            }
            "diagram" {
                $list = New-Object System.Collections.ArrayList
                foreach ($a in $b.arrows) {
                    $ln = $shapes.AddLine($ix + [double]$a[0] * $iw, $y + (U $a[1]), $ix + [double]$a[2] * $iw, $y + (U $a[3]))
                    $ln.Line.ForeColor.RGB = $Pal.navy
                    $ln.Line.Weight = 4
                    $ln.Line.EndArrowheadStyle = 2
                    [void]$list.Add($ln)
                }
                foreach ($d in $b.boxes) {
                    $fill = $Pal.white; $line = $Pal.navy; $ink = $Pal.ink
                    if ($d.style -eq "detr") { $fill = $Pal.detr; $line = $null; $ink = $Pal.white }
                    if ($d.style -eq "frcnn") { $fill = $Pal.frcnn; $line = $null; $ink = $Pal.ink }
                    $bx = Add-Box ($ix + [double]$d.x * $iw) ($y + (U $d.y)) ([double]$d.w * $iw) (U $d.h) $fill $line 3 ([string]$d.text) $b.size $ink 2 $false 6
                    [void]$list.Add($bx)
                }
                $made = $list.ToArray()
                $y += (U $b.height) + (U 0.14)
            }
            default { throw "unknown block type: $($b.type)" }
        }
        foreach ($m in $made) { [void]$cur.Add($m) }
    }
    $end = $y - (U 0.16)
    $slack = $bodyBottom - $end
    Write-Host ("column {0}: content ends at {1:N2} in, limit {2:N2} in, free space {3:N2} in" -f ($ci + 1), ($end / 72), ($bodyBottom / 72), ($slack / 72))
    if ($slack -lt 0) { [void]$warnings.Add("column $($ci + 1) is too long by $([Math]::Round(-$slack / 72, 2)) in") }
    if (($slack -gt 0) -and ($sections.Count -gt 1)) {
        $step = [Math]::Min($slack / ($sections.Count - 1), (U 1.0))
        for ($k = 1; $k -lt $sections.Count; $k++) {
            foreach ($m in $sections[$k]) { $m.Top = $m.Top + $k * $step }
        }
    }
}

# ---------------------------------------------------------------- save
Log "columns done"
$ppt.DisplayAlerts = 1
$pres.SaveAs("$dir\$Name.pdf", 32)
$slide.Export("$dir\${Name}_preview.png", "PNG", 4800, 3600)
$pres.SaveAs("$dir\$Name.pptx", 24)
$pres.Close()
if (($ppt.Presentations.Count -eq 0) -and ($ppt.Visible -eq 0)) { $ppt.Quit() }
[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt)

foreach ($w in $warnings) { Write-Host "WARNING: $w" }
if ($warnings.Count -eq 0) { Write-Host "no warnings" }
Write-Host "wrote $Name.pptx, $Name.pdf and ${Name}_preview.png"
