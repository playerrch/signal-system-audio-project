$ErrorActionPreference = "Stop"

$reportDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$md = Join-Path $reportDir "report.md"
$pdf = Join-Path $reportDir "report.pdf"

Write-Host "[build_pdf] source: $md"

try {
    pandoc $md -o $pdf --pdf-engine=xelatex -V mainfont="Microsoft YaHei"
    Write-Host "[build_pdf] success via pandoc + xelatex"
    exit 0
} catch {
    Write-Host "[build_pdf] pandoc/xelatex failed, trying markdown-pdf..."
}

try {
    npx markdown-pdf $md
    $gen = Join-Path $reportDir "report.pdf"
    if (Test-Path $gen) {
        Write-Host "[build_pdf] success via markdown-pdf"
        exit 0
    }
} catch {
    Write-Host "[build_pdf] markdown-pdf failed, trying weasyprint..."
}

try {
    python -m weasyprint $md $pdf
    Write-Host "[build_pdf] success via weasyprint"
    exit 0
} catch {
    Write-Host "[build_pdf] all methods failed, keep report.md as deliverable"
    exit 1
}
