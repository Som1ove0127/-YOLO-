// Build with the Windows .NET Framework compiler. No administrative privileges.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
using System.Text;
using System.Collections.Generic;
using Microsoft.Win32;

class Launcher {
    static readonly string Here = AppDomain.CurrentDomain.BaseDirectory;
    static string Local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
#if SETUP
    const string Registration = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\StoveGuard";
    const string Run = @"Software\Microsoft\Windows\CurrentVersion\Run";
    static void CheckLink(string path) {
        if ((Directory.Exists(path) || File.Exists(path)) &&
            (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            throw new Exception("程序目录包含链接，无法安全更新或移除，请检查 " + path);
    }
    static void CheckClosed(string target) {
        string app = Path.Combine(target, @"runtime\pythonw.exe");
        foreach (Process p in Process.GetProcessesByName("pythonw")) {
            try {
                if (String.Equals(p.MainModule.FileName, app, StringComparison.OrdinalIgnoreCase))
                    throw new IOException("灶安正在运行，请先从系统托盘完全退出。");
            } catch (System.ComponentModel.Win32Exception) {
                // Processes belonging to other Windows users may be unreadable.
            } catch (InvalidOperationException) {
                // Process already exited.
            } finally { p.Dispose(); }
        }
    }
    // The immutable file list belongs to this build. Never recursively delete the install tree.
    static string[] Files() {
        using (var stream = typeof(Launcher).Assembly.GetManifestResourceStream("payload"))
        using (var reader = new StreamReader(stream, Encoding.UTF8))
            return reader.ReadToEnd().Split(new char[] {'\n','\r'}, StringSplitOptions.RemoveEmptyEntries);
    }
    static void Payload(string source, string target, bool remove) {
        string root = Path.GetFullPath(target).TrimEnd('\\') + "\\";
        CheckLink(target);
        var folders = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var files = Files();
        foreach (string name in files) {
            string path = Path.GetFullPath(Path.Combine(root, name));
            if (Path.IsPathRooted(name) || !path.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                throw new IOException("无效的安装文件名");
            for (string folder = Path.GetDirectoryName(path); folder.Length >= root.Length;
                 folder = Path.GetDirectoryName(folder)) {
                if (!folders.Add(folder)) break;
                CheckLink(folder);
            }
            CheckLink(path);
            if (!remove && !File.Exists(Path.Combine(source, name)))
                throw new FileNotFoundException("缺少安装文件 " + name);
        }
        if (!remove) {
            Directory.CreateDirectory(target);
            foreach (string folder in folders) Directory.CreateDirectory(folder);
        }
        foreach (string name in files) {
            string path = Path.Combine(root, name);
            if (remove) {
                if (File.Exists(path)) File.Delete(path);
            } else {
                File.Copy(Path.Combine(source, name), path, true);
            }
        }
        if (remove) {
            var ordered = new List<string>(folders);
            ordered.Add(target);
            ordered.Sort((a,b) => b.Length.CompareTo(a.Length));
            foreach (string dir in ordered)
                if (Directory.Exists(dir) && Directory.GetFileSystemEntries(dir).Length == 0)
                    Directory.Delete(dir, false);
        }
    }
    static void Uninstall(string target, string startup) {
        if (MessageBox.Show("移除灶安客户端、快捷方式和开机启动项？\n保留账号、设置、视频、事件和截图。",
            "卸载灶安", MessageBoxButtons.OKCancel, MessageBoxIcon.Question,
            MessageBoxDefaultButton.Button2) != DialogResult.OK) return;
        CheckClosed(target);
        Payload(null, target, true);
        foreach (var kind in new [] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs }) {
            string path = Path.Combine(Environment.GetFolderPath(kind), "灶安 StoveGuard.lnk");
            if (!File.Exists(path)) continue;
            dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
            string linked = shell.CreateShortcut(path).TargetPath;
            if (String.Equals(linked, startup, StringComparison.OrdinalIgnoreCase)) File.Delete(path);
        }
        using (var key = Registry.CurrentUser.OpenSubKey(Run, true))
            if (key != null && (string)key.GetValue("StoveGuard") == "\"" + startup + "\"")
                key.DeleteValue("StoveGuard", false);
        Registry.CurrentUser.DeleteSubKey(Registration, false);
        MessageBox.Show("程序已移除。本机数据和设置已保留。", "灶安");
    }
    static void Shortcut(string folder, string app) {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link = shell.CreateShortcut(Path.Combine(folder, "灶安 StoveGuard.lnk"));
        link.TargetPath = app;
        link.WorkingDirectory = Path.GetDirectoryName(app);
        link.IconLocation = app + ",0";
        link.Save();
    }
#endif
    [STAThread]
    static int Main(string[] args) {
        bool quiet = Array.IndexOf(args, "--quiet") >= 0;
        try {
#if SETUP
            string source = Path.Combine(Here, "StoveGuard");
            string target = Path.Combine(Local, "Programs", "StoveGuard");
            string startup = Path.Combine(target, "StoveGuard.exe");
            if (Array.IndexOf(args, "--uninstall") >= 0) {
                Uninstall(target, startup);
                return 0;
            }
            if (!File.Exists(Path.Combine(source, "runtime", "pythonw.exe")) ||
                !File.Exists(Path.Combine(source, "desktop.pyw")))
                throw new Exception("安装文件不完整，请将 Setup.exe 与 StoveGuard 文件夹放在一起。");
            if (!quiet && MessageBox.Show("安装灶安到 " + target + " 并创建快捷方式？\n更新前请先完全退出桌面应用。",
                "灶安安装程序", MessageBoxButtons.OKCancel) != DialogResult.OK) return 0;
            if (Directory.Exists(target) && !File.Exists(startup))
                throw new Exception("目标目录已存在且不是灶安安装目录，请先检查。");
            CheckClosed(target);
            Payload(source, target, false);
            string localData = Path.Combine(Local, "StoveGuard");
            Directory.CreateDirectory(localData);
            string maintenance = Path.Combine(localData, "Maintenance.exe");
            File.Copy(Application.ExecutablePath, maintenance, true);
            using (var key = Registry.CurrentUser.CreateSubKey(Registration)) {
                key.SetValue("DisplayVersion", typeof(Launcher).Assembly.GetName().Version.ToString(3));
                key.SetValue("DisplayName", "灶安 StoveGuard");
                key.SetValue("DisplayIcon", startup);
                key.SetValue("InstallLocation", target);
                key.SetValue("UninstallString", "\"" + maintenance + "\" --uninstall");
                key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            }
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
