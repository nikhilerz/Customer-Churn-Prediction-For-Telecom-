@echo off
echo Running Customer Churn Prediction Project...
echo Using Python at: C:\Users\ADMIN\miniconda3\python.exe

"C:\Users\ADMIN\miniconda3\python.exe" main.py

if %errorlevel% neq 0 (
    echo.
    echo Execution failed! Please check the error above.
    pause
) else (
    echo.
    echo Execution completed successfully.
    pause
)
