using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using DwgSketch.Core;

namespace DwgSketch.Acad;

/// <summary>Запуск Python-движка отдельным процессом с прогрессом и отменой по Esc.</summary>
public static class EngineRunner
{
    [DllImport("user32.dll")] private static extern short GetAsyncKeyState(int vKey);
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);

    public sealed record Outcome(bool Cancelled, bool Ok, string Error);

    public static Outcome Run(Settings s, string input, string outputJson, string style, string density, int detail, double lineScale, double edge,
        Point2[]? clipPx, Action<int, string> onProgress)
    {
        var psi = new ProcessStartInfo
        {
            FileName = s.PythonPath,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            WorkingDirectory = string.IsNullOrEmpty(s.EnginePath) ? Environment.CurrentDirectory : s.EnginePath,
        };
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        psi.Arguments = "-m dwgsketch_engine run --input " + Q(input) + " --output " + Q(outputJson)
            + " --style " + style + " --density " + density + " --detail " + detail
            + " --line-scale " + lineScale.ToString("R", System.Globalization.CultureInfo.InvariantCulture)
            + " --edge " + edge.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        if (clipPx is { Length: >= 3 })
        {
            var sb = new StringBuilder();
            foreach (Point2 p in clipPx)
            {
                sb.Append(p.X.ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(',')
                  .Append(p.Y.ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(';');
            }

            psi.Arguments += " --clip " + Q(sb.ToString().TrimEnd(';'));
        }

        var lines = new ConcurrentQueue<string>();
        var err = new StringBuilder();
        using var proc = new Process { StartInfo = psi };
        proc.OutputDataReceived += (_, e) => { if (e.Data != null) lines.Enqueue(e.Data); };
        proc.ErrorDataReceived += (_, e) => { if (e.Data != null) lock (err) err.AppendLine(e.Data); };
        try
        {
            proc.Start();
        }
        catch (System.ComponentModel.Win32Exception ex)
        {
            return new Outcome(false, false, $"Не удалось запустить Python ({s.PythonPath}): {ex.Message}. Проверьте {Settings.FilePath}.");
        }

        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();

        while (!proc.HasExited)
        {
            Drain(lines, onProgress);
            if (EscPressed())
            {
                try { proc.Kill(); } catch (InvalidOperationException) { }
                return new Outcome(true, false, string.Empty);
            }

            System.Windows.Forms.Application.DoEvents();
            Thread.Sleep(40);
        }

        proc.WaitForExit();
        Drain(lines, onProgress);
        if (proc.ExitCode != 0)
        {
            string e;
            lock (err) e = err.ToString().Trim();
            return new Outcome(false, false, string.IsNullOrEmpty(e) ? $"Движок завершился с кодом {proc.ExitCode}." : e);
        }

        return new Outcome(false, true, string.Empty);
    }

    private static void Drain(ConcurrentQueue<string> q, Action<int, string> onProgress)
    {
        while (q.TryDequeue(out string? line))
        {
            if (line.StartsWith("PROGRESS ", StringComparison.Ordinal))
            {
                string[] parts = line.Split(new[] { ' ' }, 3);
                if (parts.Length >= 2 && int.TryParse(parts[1], out int v))
                {
                    onProgress(v, parts.Length > 2 ? parts[2] : string.Empty);
                }
            }
        }
    }

    /// <summary>Esc нажата, пока AutoCAD — активное окно.</summary>
    private static bool EscPressed()
    {
        if ((GetAsyncKeyState(0x1B) & 0x8000) == 0)
        {
            return false;
        }

        GetWindowThreadProcessId(GetForegroundWindow(), out uint pid);
        return pid == (uint)Process.GetCurrentProcess().Id;
    }

    private static string Q(string s) => "\"" + s.Replace("\"", "\\\"") + "\"";
}
