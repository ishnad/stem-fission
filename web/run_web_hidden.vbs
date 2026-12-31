Set WshShell = CreateObject("WScript.Shell")
Set Fso = CreateObject("Scripting.FileSystemObject")
WebDir = Fso.GetParentFolderName(WScript.ScriptFullName)
RepoRoot = Fso.GetParentFolderName(WebDir)
DataDir = WebDir & "\data"
If Not Fso.FolderExists(DataDir) Then
    Fso.CreateFolder(DataDir)
End If
LogFile = DataDir & "\server.log"
PythonExe = RepoRoot & "\.venv\Scripts\python.exe"

WshShell.CurrentDirectory = RepoRoot
Do
    WshShell.Run "cmd /c """"" & PythonExe & """ -u -m web.app >> """ & LogFile & """ 2>&1""", 0, True
    WScript.Sleep 5000
Loop
