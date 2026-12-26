# Dựng lại toàn bộ sơ đồ mục 3.5 (PNG 300 dpi và SVG). Cần Java và plantuml.jar.
param([string]$Jar = "$env:APPDATA\JetBrains\IdeaIC2024.1\plugins\plantuml4idea\lib\plantuml-mit-1.2024.7.jar")
$out = Join-Path $PSScriptRoot "..\figures\muc_3_5"
foreach ($f in "png", "svg") { java -jar $Jar -charset UTF-8 "-t$f" -o (Resolve-Path $out) "$PSScriptRoot\??_*.puml" }
