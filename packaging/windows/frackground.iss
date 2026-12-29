; Frackground OBS Studio Plugin Installer (Windows x64)
; Installs to OBS Studio 28+ official per-machine plugin directory:
;   %ProgramData%\obs-studio\plugins\frackground\

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0-alpha.6"
#endif

#ifndef StageDir
  #define StageDir "..\..\dist\win64-stage"
#endif

#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

#ifndef OutputBaseName
  #define OutputBaseName "frackground-v0.1.0-alpha.6-windows-x64-installer"
#endif

[Setup]
AppId={{E59A3D61-8B1A-4D7E-A74F-9C2F5D78C104}
AppName=Frackground for OBS Studio
AppVersion={#MyAppVersion}
AppPublisher=InfectedResearch
AppPublisherURL=https://github.com/infectedresearch/obs-frackground
AppSupportURL=https://github.com/infectedresearch/obs-frackground/issues
DefaultDirName={commonappdata}\obs-studio\plugins\frackground
DisableDirPage=yes
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseName}
Compression=lzma2/normal
SolidCompression=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
CloseApplications=yes
CloseApplicationsFilter=obs64.exe,obs32.exe
WizardStyle=modern
UninstallDisplayName=Frackground for OBS Studio ({#MyAppVersion})

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Messages]
FinishedLabel=Frackground has been installed for OBS Studio.%n%nRestart OBS Studio, right-click your camera source -> Filters -> + -> "Frackground Background Removal".%n%nGPU acceleration uses DirectML (NVIDIA, AMD, and Intel GPUs) automatically.
