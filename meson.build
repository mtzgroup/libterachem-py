project('libterachem-py', 'cpp',
  version: '2026.9.0',
  meson_version: '>= 1.10.0',
  default_options: ['cpp_std=c++17', 'warning_level=1', 'b_ndebug=true'],
)

fs = import('fs')
py = import('python').find_installation(pure: false)

# ---------------------
# TeraChem runtime root
# ---------------------
tc = get_option('terachem')
tc = tc != '' ? tc : run_command('printenv', 'TeraChem', check: false).stdout().strip()
if tc == ''
  error('Set -Dterachem=<TeraChem/libterachem-py-rt build dir>, or the $TeraChem env var')
endif
tc = fs.is_absolute(tc) ? tc : meson.global_source_root() / tc
tc_inc = tc / 'include'
tc_lib = tc / 'lib'
assert(fs.is_dir(tc_inc), 'TeraChem build include dir not found: ' + tc_inc)
assert(fs.is_dir(tc_lib), 'TeraChem build lib dir not found: ' + tc_lib)

# ------------------
# Box specifications
# ------------------
# [box name, function-name prefix, public header]
box_specs = [
  ['intbox',      'IBox',        'intbox.h'],
  ['gpubox',      'GPUBox',      'gpubox.h'],
  ['gridbox',     'GridBox',     'gridbox.h'],
  ['dftbox',      'DftBox',      'dftbox.h'],
  ['periodicbox', 'PeriodicBox', 'periodicbox.h'],
  ['cibox',       'CIBox',       'dcibox.h'],
  ['thcfitbox',   'THCFitBox',   'thcfitbox.h'],
]
# boxes with hand-written bindings in src/types/<box>.cpp and terachem_box/types/<box>.py
type_boxes = ['periodicbox', 'cibox', 'thcfitbox']

box_names = []
gen_specs = []
foreach s : box_specs
  box_names += s[0]
  gen_specs += '@0@:@1@:@2@'.format(s[0], s[1], s[2])
endforeach

# ---------------
# Code generation
# ---------------
gen_env = {'PYTHONPATH': meson.current_source_dir()}
gen_argv = [py, '-m', 'gen', tc_inc, gen_specs, '--types', type_boxes]
gen = run_command(gen_argv,
  '--cpp-out', meson.current_source_dir() / 'src',
  '--py-out', meson.current_source_dir() / 'terachem_box',
  '--print-deps',
  env: gen_env, check: true)
# Declare configuration dependencies on headers and gen itself.
foreach f : gen.stdout().strip().split('\n')
  fs.read(f)
endforeach

run_target('gen-jl', command: gen_argv + ['--jl'], env: gen_env)

# ------------
# Dependencies
# ------------
nanobind_dep = dependency('nanobind')
cuda_inc = dependency('cuda').partial_dependency(compile_args: true, includes: true)

# Boxes will be resolved dynamically.
box_link_args = ['-L' + tc_lib]
box_libraries = []
foreach b : box_names
  box_link_args += '-l' + b
  box_libraries += tc_lib / ('lib' + b + '.so')
endforeach

# ----------------
# Extension module
# ----------------
ext_sources = ['src/lib.cpp']
foreach b : box_names
  ext_sources += 'src/' + b + '.cpp'
endforeach
foreach t : type_boxes
  ext_sources += 'src/types/' + t + '.cpp'
endforeach

# terachem_box/_core.abi3.so
py.extension_module('_core',
  ext_sources,
  include_directories: include_directories('src'),
  dependencies: [nanobind_dep, cuda_inc],
  cpp_args: ['-fvisibility=hidden', '-I' + tc_inc],
  link_args: box_link_args + ['-Wl,--gc-sections', '-Wl,--enable-new-dtags', '-Wl,--exclude-libs=libstdc++_nonshared.a'],
  link_depends: box_libraries,
  limited_api: '3.12',
  install: true,
  install_dir: py.get_install_dir() / 'terachem_box')

# --------
# Packages
# --------
foreach pkg : ['tc', 'terachem_util', 'terachem_box']
  install_subdir(pkg, install_dir: py.get_install_dir(), exclude_directories: ['__pycache__'])
endforeach
