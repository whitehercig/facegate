#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int project_path(char *out, size_t capacity) {
    char binary[PATH_MAX];
    char root[PATH_MAX];
    uint32_t size = sizeof(binary);
    if (_NSGetExecutablePath(binary, &size) != 0) {
        return 0;
    }
    char *slash = strrchr(binary, '/');
    if (slash == NULL) {
        return 0;
    }
    *slash = '\0';
    int written = snprintf(root, sizeof(root), "%s/../../..", binary);
    return written >= 0 && (size_t)written < sizeof(root)
        && capacity >= PATH_MAX && realpath(root, out) != NULL;
}

int main(void) {
    char root[PATH_MAX];
    char python[PATH_MAX + 32];
    char script[PATH_MAX + 32];
    char cache[PATH_MAX + 32];
    if (!project_path(root, sizeof(root))) {
        fputs("Unable to locate the FaceGate project.\n", stderr);
        return 1;
    }
    snprintf(python, sizeof(python), "%s/.venv/bin/python", root);
    snprintf(script, sizeof(script), "%s/main.py", root);
    snprintf(cache, sizeof(cache), "%s/.venv/matplotlib", root);
    unsetenv("PYTHONPATH");
    unsetenv("PYTHONHOME");
    setenv("__PYVENV_LAUNCHER__", python, 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("MPLCONFIGDIR", cache, 1);

    void *library = dlopen(FACEGATE_LIBPYTHON, RTLD_NOW | RTLD_GLOBAL);
    if (library == NULL) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    int (*python_main)(int, char **) = dlsym(library, "Py_BytesMain");
    if (python_main == NULL) {
        fputs("Unable to initialize the Python interpreter.\n", stderr);
        return 1;
    }
    char *args[] = {python, script, NULL};
    return python_main(2, args);
}
