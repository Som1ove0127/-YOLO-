// Build with the Windows .NET Framework compiler. No administrative privileges.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
using System.Text;

class Launcher {
    static readonly string Here = AppDomain.CurrentDomain.BaseDirectory;
    static string Local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    static void CopyFolder(string source, string target) {
        Directory.CreateDirectory(target);
        foreach (string file in Directory.GetFiles(source))
            File.Copy(file, Path.Combine(target, Path.GetFileName(file)), true);
        foreach (string dir in Directory.GetDirectories(source)) {
            if ((File.GetAttributes(dir) & FileAttributes.ReparsePoint) != 0) continue;
            CopyFolder(dir, Path.Combine(target, Path.GetFileName(dir)));
        }
    }
    static void Shortcut(string folder, string app) {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link = shell.CreateShortcut(Path.Combine(folder, "灶安 StoveGuard.lnk"));
        link.TargetPath = app;
        link.WorkingDirectory = Path.GetDirectoryName(app);
        link.IconLocation = app + ",0";
        link.Save();
    }
    [STAThread]
    static int Main(string[] args) {
        bool quiet = Array.IndexOf(args, "--quiet") >= 0;
        try {
#if SETUP
            string source = Path.Combine(Here, "StoveGuard");
            string target = Path.Combine(Local, "Programs", "StoveGuard");
            string startup = Path.Combine(target, "StoveGuard.exe");
            if (!File.Exists(Path.Combine(source, "runtime", "pythonw.exe")) ||
                !File.Exists(Path.Combine(source, "desktop.pyw")))
                throw new Exception("安装文件不完整，请将 Setup.exe 与 StoveGuard 文件夹放在一起。");
            if (!quiet && MessageBox.Show("安装灶安到 " + target + " 并创建快捷方式？\n更新前请先完全退出桌面应用。",
                "灶安安装程序", MessageBoxButtons.OKCancel) != DialogResult.OK) return 0;
            if (Directory.Exists(target) && !File.Exists(startup))
                throw new Exception("目标目录已存在且不是灶安安装目录，请先检查。");
            CopyFolder(source, target);
            string localData = Path.Combine(Local, "StoveGuard");
            Directory.CreateDirectory(localData);
            string pointer = Path.Combine(localData, "workspace.txt");
            string existing = Path.GetFullPath(Path.Combine(Here, @"..\..\outputs\handoff-preview"));
            if (!File.Exists(pointer) && File.Exists(Path.Combine(existing, @"outputs\stove_guard.db"))
                && !File.Exists(Path.Combine(localData, @"data\outputs\stove_guard.db")))
                File.WriteAllText(pointer, existing, new UTF8Encoding(false));
            Shortcut(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), startup);
            Shortcut(Environment.GetFolderPath(Environment.SpecialFolder.Programs), startup);
            if (!quiet) Process.Start(startup);
#else
            bool smoke = Array.IndexOf(args, "--smoke-test") >= 0;
            var start = new ProcessStartInfo(Path.Combine(Here, @"runtime\pythonw.exe"),
                "-I -B \"" + Path.Combine(Here, "desktop.pyw") + "\"" + (smoke ? " --smoke-test" : ""));
            start.WorkingDirectory = Here;
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            Process child = Process.Start(start);
            if (smoke) {
                child.WaitForExit();
                return child.ExitCode;
            }
#endif
            return 0;
        } catch (Exception err) {
            if (!quiet) MessageBox.Show(err.Message, "灶安", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
