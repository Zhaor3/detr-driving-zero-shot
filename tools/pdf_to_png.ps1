# Turn the pages of a PDF into PNG pictures, to look at a build without opening a PDF reader.
# Uses the PDF renderer that comes with Windows (Windows.Data.Pdf), so nothing has to be installed.
#
#   .\tools\pdf_to_png.ps1 -Pdf paper\main.pdf -OutDir <folder> [-Width 1700]
param([Parameter(Mandatory)][string]$Pdf, [Parameter(Mandatory)][string]$OutDir, [int]$Width = 1700)

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]

$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 }
$asTaskOp = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$asTaskAction = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1

function Wait-Operation($operation, [type]$resultType) {
    $task = $asTaskOp.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $null = $task.Wait(-1)
    $task.Result
}

$pdfPath = (Resolve-Path -LiteralPath $Pdf).Path
$null = New-Item -ItemType Directory -Force -Path $OutDir
$outPath = (Resolve-Path -LiteralPath $OutDir).Path
$file = Wait-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($pdfPath)) ([Windows.Storage.StorageFile])
$doc = Wait-Operation ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
$stem = [System.IO.Path]::GetFileNameWithoutExtension($pdfPath)
for ($i = 0; $i -lt $doc.PageCount; $i++) {
    $page = $doc.GetPage($i)
    $options = New-Object Windows.Data.Pdf.PdfPageRenderOptions
    $options.DestinationWidth = [uint32]$Width
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $null = $asTaskAction.Invoke($null, @($page.RenderToStreamAsync($stream, $options))).Wait(-1)
    $target = Join-Path $outPath ("{0}_page{1}.png" -f $stem, ($i + 1))
    $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream.GetInputStreamAt(0))
    $out = [System.IO.File]::Create($target)
    $reader.CopyTo($out)
    $out.Close(); $reader.Close(); $stream.Dispose(); $page.Dispose()
    Write-Output ("{0}  ({1:N1} x {2:N1} in)" -f $target, ($page.Size.Width / 96), ($page.Size.Height / 96))
}
