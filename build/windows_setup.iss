; Setup file for Windows, made with Inno Setup 6 from dist\DiGiTerra. build\build_windows_setup.bat runs it.
; The setup installs for one user and needs no administrator. An administrator can install for all users.

#ifndef AppVersion
  #error Give the version: ISCC /DAppVersion=0.4.1 build\windows_setup.iss
#endif

[Setup]
; Windows finds an earlier version by this ID, so the ID never changes.
AppId={{6B0E2C1A-6C0B-4E0B-9C6E-3D1F6C2B7A54}
AppName=DiGiTerra
AppVersion={#AppVersion}
AppVerName=DiGiTerra {#AppVersion}
AppPublisher=Rowan R. Terra and Paige E. DiGirolamo
AppPublisherURL=https://github.com/rowanterra/DiGiTerra
AppSupportURL=https://github.com/rowanterra/DiGiTerra/issues
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\DiGiTerra
DisableProgramGroupPage=yes
DisableDirPage=auto
DisableReadyPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; The open copy of DiGiTerra holds this name (core/one_window.py). The setup and the
; uninstaller then ask the user to close the window first.
AppMutex=DiGiTerra_is_open
LicenseFile=..\LICENSE
SetupIconFile=..\static\Terra_Axe_Logo.ico
UninstallDisplayIcon={app}\DiGiTerra.exe
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
; The README links to this name in the newest release, so the name has no version.
OutputBaseFilename=DiGiTerra-Windows-Setup

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Files of an earlier version that the new version does not have.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\DiGiTerra\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\docs\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\DiGiTerra"; Filename: "{app}\DiGiTerra.exe"
Name: "{autodesktop}\DiGiTerra"; Filename: "{app}\DiGiTerra.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DiGiTerra.exe"; Description: "{cm:LaunchProgram,DiGiTerra}"; Flags: nowait postinstall skipifsilent

[Code]
const
  WebViewKey = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function WebViewIsIn(RootKey: Integer; Folder: String): Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(RootKey, Folder + WebViewKey, 'pv', Version)
    and (Version <> '') and (Version <> '0.0.0.0');
end;

{ The window of DiGiTerra is a web view of Microsoft Edge. Windows 11 has it, and an old Windows 10 can lack it. }
procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall)
    and not WebViewIsIn(HKLM32, 'SOFTWARE\')
    and not WebViewIsIn(HKLM64, 'SOFTWARE\')
    and not WebViewIsIn(HKCU, 'Software\') then
    SuppressibleMsgBox('DiGiTerra is installed, but its window needs the Microsoft Edge WebView2 Runtime, '
      + 'which this computer does not have. Install the runtime from Microsoft before you open DiGiTerra:'
      + #13#10#13#10 + 'https://developer.microsoft.com/microsoft-edge/webview2/', mbInformation, MB_OK, IDOK);
end;
