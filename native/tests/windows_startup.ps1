param([Parameter(Mandatory)][string]$Executable,
      [Parameter(Mandatory)][string]$ReferenceIcon,
      [Parameter(Mandatory)][string]$IconPreview)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
if (-not ('AstroStartup' -as [type])) {
    Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class AstroStartup {
    [StructLayout(LayoutKind.Sequential)]
    public struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32")] public static extern bool IsZoomed(IntPtr hwnd);
    [DllImport("user32")] public static extern bool ShowWindowAsync(IntPtr hwnd, int command);
    [DllImport("user32")] public static extern bool GetWindowRect(IntPtr hwnd, out Rect rect);
    [DllImport("user32")] public static extern IntPtr SendMessageW(IntPtr hwnd, uint message, IntPtr kind, IntPtr dpi);
    [DllImport("user32")] public static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
}
'@
}

function Assert-Artwork($Bitmap, $Expected) {
    $sample = [Drawing.Bitmap]::new($Bitmap, $Expected.Size)
    try {
        $errorSum = 0
        for ($y = 0; $y -lt $sample.Height; $y++) {
            for ($x = 0; $x -lt $sample.Width; $x++) {
                $a = $sample.GetPixel($x, $y)
                $b = $Expected.GetPixel($x, $y)
                $errorSum += [Math]::Abs($a.R - $b.R) + [Math]::Abs($a.G - $b.G) + [Math]::Abs($a.B - $b.B)
            }
        }
        if ($errorSum / (3 * $sample.Width * $sample.Height) -gt 20) { throw 'Unexpected application artwork' }
    } finally { $sample.Dispose() }
}

$previousDpi = [AstroStartup]::SetThreadDpiAwarenessContext([IntPtr](-4))
$app = Start-Process $Executable -WorkingDirectory $env:RUNNER_TEMP -PassThru
try {
    $timeout = [Diagnostics.Stopwatch]::StartNew()
    do {
        Start-Sleep -Milliseconds 100
        $app.Refresh()
        if ($app.HasExited -or $timeout.Elapsed.TotalSeconds -gt 30) { throw 'No maximized startup window' }
        $hwnd = $app.MainWindowHandle
    } until ($hwnd -ne [IntPtr]::Zero -and [AstroStartup]::IsZoomed($hwnd))

    $work = [Windows.Forms.Screen]::FromHandle($hwnd).WorkingArea
    $rect = [AstroStartup+Rect]::new()
    if (-not [AstroStartup]::GetWindowRect($hwnd, [ref]$rect)) { throw 'Cannot read window bounds' }
    foreach ($edge in 'Left','Right','Top','Bottom') {
        # A maximized Win32 frame includes a few invisible resize-border pixels.
        if ([Math]::Abs($rect.$edge - $work.$edge) -gt 18) { throw "Window differs from the working area at $edge" }
    }
    $expected = ([Drawing.Icon]::new($ReferenceIcon, 32, 32)).ToBitmap()
    Assert-Artwork ([Drawing.Icon]::ExtractAssociatedIcon($Executable).ToBitmap()) $expected
    $handle = [AstroStartup]::SendMessageW($hwnd, 0x007F, [IntPtr]1, [IntPtr]::Zero) # WM_GETICON, ICON_BIG
    if ($handle -eq [IntPtr]::Zero) { throw 'Window has no taskbar icon' }
    $actual = [Drawing.Icon]::FromHandle($handle).ToBitmap()
    Assert-Artwork $actual $expected
    $actual.Save($IconPreview, [Drawing.Imaging.ImageFormat]::Png)

    [void][AstroStartup]::ShowWindowAsync($hwnd, 9) # SW_RESTORE
    $timeout.Restart()
    while ([AstroStartup]::IsZoomed($hwnd)) {
        if ($timeout.Elapsed.TotalSeconds -gt 5) { throw 'Window did not restore' }
        Start-Sleep -Milliseconds 50
    }
    Write-Output "Maximized to $work, restored, and verified executable and taskbar artwork."
} finally {
    [void][AstroStartup]::SetThreadDpiAwarenessContext($previousDpi)
    if (-not $app.HasExited) {
        [void]$app.CloseMainWindow()
        if (-not $app.WaitForExit(5000)) { $app.Kill() }
    }
    $app.Dispose()
}
