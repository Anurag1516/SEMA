API_INDEX = {
    # ---- Injection & Memory ----
    180: "CreateRemoteThread",
    338: "CreateRemoteThreadEx",
    190: "WriteProcessMemory",
    187: "ReadProcessMemory",
    192: "NtAllocateVirtualMemory",
    207: "NtProtectVirtualMemory",
    195: "NtCreateSection",
    203: "NtMapViewOfSection",

    # ---- Process ----
    179: "CreateProcessInternalW",
    181: "CreateThread",

    # ---- Network / C2 ----
    122: "URLDownloadToFileW",
    151: "WSAConnect",
    154: "WSASend",
    168: "Recv",
    162: "connect",
    175: "socket",

    # ---- Registry / Persistence ----
    232: "RegOpenKeyExW",
    239: "RegSetValueExW",
    221: "RegCreateKeyExA",
    222: "RegCreateKeyExW",

    # ---- Services ----
    265: "CreateServiceA",
    266: "CreateServiceW",
    275: "StartServiceW",

    # ---- Evasion ----
    287: "IsDebuggerPresent",
    323: "NtQuerySystemInformation",
    28: "SetUnhandledExceptionFilter",

    # ---- Loader / DLL ----
    291: "LdrGetProcedureAddress",
    292: "LdrLoadDll",
    293: "LdrUnloadDll",
}
