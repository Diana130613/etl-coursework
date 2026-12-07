param(
    [string]$JavaPath = 'java',
    [string]$PlantUmlJar = ''
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($PlantUmlJar)) {
    $PlantUmlJar = Join-Path $projectRoot '.qa\tools\plantuml-mit-1.2026.10.jar'
}
$jarPath = (Resolve-Path -LiteralPath $PlantUmlJar).Path
$expectedHash = '30a66b81a16127fd3ec560992f31964fe9ae3f1233c614ef4558a4558a21489e'
$actualHash = (Get-FileHash -LiteralPath $jarPath -Algorithm SHA256).Hash
if ($actualHash.ToLowerInvariant() -ne $expectedHash) {
    throw 'Контрольная сумма PlantUML не соответствует закрепленной версии.'
}
$diagrams = Get-ChildItem -LiteralPath (Join-Path $projectRoot 'docs\diagrams') -Filter '*.puml' |
    Where-Object { -not $_.Name.StartsWith('_') } |
    Sort-Object Name
if ($diagrams.Count -ne 5) {
    throw 'Ожидались пять исходников диаграмм.'
}
$diagramPaths = @($diagrams.FullName)
& $JavaPath '-Djava.awt.headless=true' -jar $jarPath -charset UTF-8 -checkonly @diagramPaths
if ($LASTEXITCODE -ne 0) {
    throw 'PlantUML обнаружил ошибку синтаксиса.'
}
foreach ($format in @('-tsvg', '-tpng')) {
    & $JavaPath '-Djava.awt.headless=true' -jar $jarPath -charset UTF-8 -nometadata $format @diagramPaths
    if ($LASTEXITCODE -ne 0) {
        throw "Не удалось построить диаграммы: $format"
    }
}
Write-Output 'Построены пять диаграмм в SVG и PNG.'
