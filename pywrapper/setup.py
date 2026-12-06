from setuptools import setup, Extension
from Cython.Distutils import build_ext
import numpy, os, platform, sys, tempfile
from os.path import join as pjoin

numpy_include = numpy.get_include()

def check_for_flag(flag_str, truemsg=False, falsemsg=False):
    enabled = os.environ.get(flag_str, "").lower() in ("on", "1", "true", "yes")

    if enabled and not truemsg == False:
        print(truemsg)
    elif not enabled and not falsemsg == False:
        print(falsemsg)
        print("   $ "+flag_str+"=ON pip install .")
    return enabled

use_cuda = check_for_flag("WITH_CUDA", \
    "Compiling with CUDA support", \
    "Compiling without CUDA support. To enable CUDA use:")
trace    = check_for_flag("TRACE", \
    "Compiling with trace enabled for Bresenham's Line", \
    "Compiling without trace enabled for Bresenham's Line")

print() 
print("--------------")
print()

# support for compiling in clang
if platform.system().lower() == "darwin":
    os.environ["MACOSX_DEPLOYMENT_TARGET"] = platform.mac_ver()[0]
    os.environ["CC"] = "c++"

def find_in_path(name, path):
    "Find a file in a search path"
    #adapted fom http://code.activestate.com/recipes/52224-find-a-file-given-a-search-path/
    for dir in path.split(os.pathsep):
        binpath = pjoin(dir, name)
        if os.path.exists(binpath):
            return os.path.abspath(binpath)
    return None

def locate_cuda():
    """Locate the CUDA toolkit.

    Returns a dict with keys 'home', 'nvcc', 'include', and 'lib64'.
    Search order: $CUDAHOME (or $CUDA_HOME), then nvcc on $PATH, then /usr/local/cuda.
    """
    home = os.environ.get('CUDAHOME') or os.environ.get('CUDA_HOME')
    if home:
        nvcc = pjoin(home, 'bin', 'nvcc')
    else:
        nvcc = find_in_path('nvcc', os.environ.get('PATH', ''))
        if nvcc is not None:
            home = os.path.dirname(os.path.dirname(nvcc))
        elif os.path.isdir("/usr/local/cuda"):
            home = "/usr/local/cuda"
            nvcc = pjoin(home, 'bin', 'nvcc')
        else:
            raise EnvironmentError('The nvcc binary could not be located in your $PATH. '
                'Either add it to your path, or set $CUDAHOME')

    cudaconfig = {'home':home, 'nvcc':nvcc,
                  'include': pjoin(home, 'include'),
                  'lib64': pjoin(home, 'lib64')}

    for key, val in cudaconfig.items():
        if not os.path.exists(val):
            raise EnvironmentError('The CUDA %s path could not be located in %s' % (key, val))

    print("Using CUDA from %s" % home)
    return cudaconfig

# GPU architecture for nvcc, e.g. CUDA_ARCH=sm_87 (Jetson Orin), sm_72 (Xavier), 86 (RTX 30xx).
# The default, "native", targets the GPU(s) on the build machine and needs CUDA >= 11.6.
def cuda_arch_flag():
    arch = os.environ.get("CUDA_ARCH", "native").strip()
    if arch.isdigit():
        arch = "sm_" + arch
    print("Compiling CUDA kernels for -arch=%s (set CUDA_ARCH to change)" % arch)
    return "-arch=" + arch


##################### Configuration ############################


# flags for the host C++ compiler (never passed to nvcc)
compiler_flags = ["-w","-std=c++11", "-ffast-math", "-fno-math-errno", "-O3"]
# Optimize for the build machine's CPU unless MARCH_NATIVE=OFF (e.g. for binaries that will run
# on other machines). Dropped automatically if the compiler rejects it (e.g. universal2 builds).
march_native = os.environ.get("MARCH_NATIVE", "on").lower() not in ("off", "0", "false", "no")
if march_native:
    compiler_flags.append("-march=native")
# flags for nvcc (.cu sources only)
nvcc_flags = ['-Xcompiler', '-fPIC', '-w', '-std=c++11', '-O3']
include_dirs = ["../", numpy_include]
depends = ["../includes/*.h"]
sources = ["RangeLibc.pyx","../vendor/lodepng/lodepng.cpp"]

CHUNK_SIZE = "262144"
NUM_THREADS = "256"

if use_cuda:
    compiler_flags.append("-DUSE_CUDA=1");        nvcc_flags.append("-DUSE_CUDA=1")
    compiler_flags.append("-DCHUNK_SIZE="+CHUNK_SIZE); nvcc_flags.append("-DCHUNK_SIZE="+CHUNK_SIZE)
    compiler_flags.append("-DNUM_THREADS="+NUM_THREADS);   nvcc_flags.append("-DNUM_THREADS="+NUM_THREADS)

    CUDA = locate_cuda()
    nvcc_flags.insert(0, cuda_arch_flag())
    include_dirs.append(CUDA['include'])
    sources.append("../includes/kernels.cu")

if trace:
    compiler_flags.append("-D_MAKE_TRACE_MAP=1")


##################################################################

def customize_compiler_for_nvcc(compiler):
    """Teach the distutils compiler to build .cu files with nvcc.

    .cu files are compiled by invoking nvcc directly with the nvcc flags; all
    other sources go through the normal host compiler with the host flags. The
    compiler object is never mutated per-file, so host flags such as
    -march=native can't leak into nvcc invocations (or vice versa).
    """
    compiler.src_extensions.append('.cu')
    default_compile = compiler._compile

    def _compile(obj, src, ext, cc_args, extra_postargs, pp_opts):
        if os.path.splitext(src)[1] == '.cu':
            compiler.spawn([CUDA['nvcc']] + cc_args + [src, '-o', obj] + extra_postargs['nvcc'])
        else:
            default_compile(obj, src, ext, cc_args, extra_postargs['gcc'], pp_opts)

    compiler._compile = _compile

def compiler_accepts(compiler, flag):
    """Check whether the host compiler accepts a flag by compiling an empty file."""
    from setuptools.errors import CompileError
    with tempfile.TemporaryDirectory() as tmp:
        src = pjoin(tmp, "flagcheck.cpp")
        with open(src, "w") as f:
            f.write("int main() { return 0; }\n")
        try:
            compiler.compile([src], output_dir=tmp, extra_postargs=[flag])
        except CompileError:
            return False
    return True

class custom_build_ext(build_ext):
    def build_extensions(self):
        if "-march=native" in compiler_flags and not compiler_accepts(self.compiler, "-march=native"):
            print("Compiler does not accept -march=native for this build, compiling without it")
            compiler_flags.remove("-march=native")
        if use_cuda:
            customize_compiler_for_nvcc(self.compiler)
        build_ext.build_extensions(self)

if use_cuda:
    ext = Extension("range_libc", sources,
                    extra_compile_args = {'gcc': compiler_flags, 'nvcc': nvcc_flags},
                    extra_link_args = ["-std=c++11"],
                    include_dirs = include_dirs,
                    library_dirs=[CUDA['lib64']],
                    libraries=['cudart'],
                    runtime_library_dirs=[CUDA['lib64']],
                    depends=depends,
                    language="c++",)
else:
    ext = Extension("range_libc", sources,
                    extra_compile_args = compiler_flags,
                    extra_link_args = ["-std=c++11"],
                    include_dirs = include_dirs,
                    depends=depends,
                    language="c++",)

# package metadata lives in pyproject.toml
setup(ext_modules=[ext], cmdclass={'build_ext': custom_build_ext})
