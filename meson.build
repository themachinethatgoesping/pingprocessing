# SPDX-FileCopyrightText: 2022 - 2023 Peter Urban, Ghent University
#
# SPDX-License-Identifier: CC0-1.0

# --- Project ---
# Define project meta data
project(
  'themachinethatgoesping_pingprocessing',
  'cpp',
  license: 'MPL-2.0',
  version: '0.18.1',
  default_options: ['warning_level=0', 'buildtype=release', 'cpp_std=c++26', 'b_lto=true', 'b_lto_mode=thin'],
  meson_version: '>=1.8.1' #there is a problem with meson 1.8.0 so just use a higher version
)

projectnamespace = 'themachinethatgoesping'

# --- Link-time optimization (LTO) -------------------------------------------
# See the top-level themachinethatgoesping meson.build for the full rationale.
# LTO is ON by default via meson's b_lto / b_lto_mode=thin (ThinLTO for
# clang/clang-cl, -flto=auto for gcc, correct LTO archiver, threads via
# b_lto_threads) set in default_options above.
#   * use_lto   - master switch; `-Duse_lto=false` disables LTO entirely.
#   * lto_cache - keep a persistent incremental LTO cache next to the build dir
#                 (default true); `-Dlto_cache=false` keeps LTO but skips the
#                 cache (what CI uses).
# Only the top-level project may set global arguments, so this block is a no-op
# when this project is built as a subproject (the parent already applies these).
if not meson.is_subproject()
  if get_option('use_lto')
    if get_option('b_lto') and get_option('lto_cache')
      _lto_cc = meson.get_compiler('cpp').get_id()
      _lto_threads = get_option('b_lto_threads')
      _lto_cache_dir = import('fs').parent(meson.global_build_root()) / 'lto_cache'
      _lto_link = []
      if _lto_cc == 'gcc'
        run_command('mkdir', '-p', _lto_cache_dir, check: true)
        _lto_link += '-flto-incremental=' + _lto_cache_dir
      elif _lto_cc == 'clang'
        if host_machine.system() == 'darwin'
          _lto_link += '-Wl,-cache_path_lto,' + _lto_cache_dir
        else
          _lto_link += '-Wl,--thinlto-cache-dir=' + _lto_cache_dir
          if _lto_threads > 0
            _lto_link += '-Wl,--thinlto-jobs=' + _lto_threads.to_string()
          endif
        endif
      elif _lto_cc == 'clang-cl'
        _lto_link += ['-Xlinker', '/lldltocache:' + _lto_cache_dir]
        if _lto_threads > 0
          _lto_link += ['-Xlinker', '/opt:lldltojobs=' + _lto_threads.to_string()]
        endif
      endif
      if _lto_link.length() > 0
        add_global_link_arguments(_lto_link, language: 'cpp')
      endif
    endif
  else
    add_global_arguments('-fno-lto', language: 'cpp')
    add_global_link_arguments('-fno-lto', language: 'cpp')
  endif
endif
# ----------------------------------------------------------------------------


# --- dependencies ---
# boost
boost_dep = dependency('boost', static: get_option('dynamic_boost').disabled())

# ext libraries


# themachinethatgoesping
# tools
tools_dep = dependency('themachinethatgoesping_tools', required: false)
navigation_dep = dependency('themachinethatgoesping_navigation', required: false)
algorithms_dep = dependency('themachinethatgoesping_algorithms', required: false)

if not tools_dep.found()
    tools_dep = subproject('tools', default_options: ['cpp_std=' + get_option('cpp_std')]).get_variable('tools_dep')
endif

if not navigation_dep.found()
    navigation_dep = subproject('navigation', default_options: ['cpp_std=' + get_option('cpp_std')]).get_variable('navigation_dep')
endif

if not algorithms_dep.found()
    algorithms_dep = subproject('algorithms', default_options: ['cpp_std=' + get_option('cpp_std')]).get_variable('algorithms_dep')
endif

# -- python modules --
if get_option('build_pythonmodule').enabled()
  pymod = import('python').find_installation(get_option('python_path'), pure: false)

  python3_dep = pymod.dependency()
  # nanobind: split mode uses a header-only frontend dependency + abi3 stable
  # ABI (the libnanobind backend lives in a separate 'nanobind_backend' module
  # imported at runtime); classic mode links libnanobind into the extension.
  # split_mode defaults to enabled only for the top-level themachinethatgoesping
  # package; standalone subproject builds default to classic (see meson_options).
  # See https://nanobind.readthedocs.io/en/latest/split_mode.html
  if get_option('split_mode').allowed()
    nanobind_subp = subproject('nanobind')
    nanobind_dep = nanobind_subp.get_variable('nanobind_frontend_dep')
    nanobind_limited_api = nanobind_subp.get_variable('nanobind_stable_abi')
  else
    nanobind_dep = dependency('nanobind', version : '>=2.9.1', required: false)
    nanobind_limited_api = ''
  endif
  
  tools_nanobind_dep = dependency('themachinethatgoesping_tools_nanobind', required: false)

  if not tools_nanobind_dep.found()
      tools_nanobind_dep = subproject('tools').get_variable('tools_nanobind_dep')
  endif

  # set path where to install sources (pythonpath/site-packages/projectnamespace)
  message('python module install directory:', pymod.get_install_dir(subdir: projectnamespace))
endif

#themachinethatgoesping meta info
meta_dep = dependency('themachinethatgoesping_meta', required: false)
if not meta_dep.found()
    meta_dep = subproject('meta').get_variable('meta_dep')
endif


# add src
subdir('src')
 
# add python files
subdir('python')
