; Inno Setup 6 script for AutoDJ. Built by packaging\build.py --installer,
; which passes /DAppVersion=<version> and the output folder (dist\).
; Installs dist\AutoDJ\ for the current user by default (no admin rights);
; the first page offers "for all users" instead.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
; AppId identifies the app for upgrades and uninstalling: never change it
AppId={{063BA00E-5727-4429-A8A5-FBB99E1800C0}
AppName=AutoDJ
AppVersion={#AppVersion}
AppVerName=AutoDJ {#AppVersion}
AppPublisher=The Cactus Man
AppPublisherURL=https://github.com/The-Cactus-Man/AutoDJ
AppSupportURL=https://github.com/The-Cactus-Man/AutoDJ/issues
AppUpdatesURL=https://github.com/The-Cactus-Man/AutoDJ/releases
DefaultDirName={autopf}\AutoDJ
DefaultGroupName=AutoDJ
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
SetupIconFile=..\autodj\gui\icons\autodj.ico
UninstallDisplayIcon={app}\AutoDJ.exe
UninstallDisplayName=AutoDJ
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputBaseFilename=AutoDJ-{#AppVersion}-setup
VersionInfoVersion={#AppVersion}
VersionInfoProductName=AutoDJ
VersionInfoCopyright=GPL-3.0-or-later

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; an upgrade replaces the whole program folder (old DLLs must not linger)
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\AutoDJ\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\AutoDJ"; Filename: "{app}\AutoDJ.exe"
Name: "{autodesktop}\AutoDJ"; Filename: "{app}\AutoDJ.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AutoDJ.exe"; Description: "{cm:LaunchProgram,AutoDJ}"; Flags: nowait postinstall skipifsilent

[Code]
// Uninstalling removes the program. The queue, settings and corrections
// (%APPDATA%\AutoDJ) and the analysis cache and logs (%LOCALAPPDATA%\AutoDJ)
// are only removed if the user says so.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data, Cache: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{userappdata}\AutoDJ');
    Cache := ExpandConstant('{localappdata}\AutoDJ');
    if (DirExists(Data) or DirExists(Cache)) and not UninstallSilent then
      if MsgBox('Also delete your AutoDJ queue, settings and corrections, and the analysis cache?'
                + #13#10#13#10 + 'Choose No to keep them for a later install.',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      begin
        DelTree(Data, True, True, True);
        DelTree(Cache, True, True, True);
      end;
  end;
end;
