@echo off
REM Usage: restore_any.bat <input_file.npy>
"C:\Program Files\Blender Foundation\Blender 4.2\4.2\python\bin\python.exe" silent_shredder_solver.py %1
pause
