@echo off
setlocal
set "project=%~dp0"
if not "%~1"=="" set "project=%~1"
if not exist "%project%\propose_masks.py" (
  echo Pass the project folder as the first argument or place this BAT in it.
  exit /b 2
)
pushd "%project%" || exit /b 2
set "target=models\segmentation"
if not exist "%target%" mkdir "%target%" || goto fail
if not exist "models\grounding-dino-tiny" mkdir "models\grounding-dino-tiny" || goto fail

echo [1/4] Manhole: Grounding DINO Tiny and SAM 2.1 Tiny
set "dino=https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71"
for %%F in (config.json preprocessor_config.json tokenizer_config.json tokenizer.json special_tokens_map.json vocab.txt model.safetensors) do (
  call :fetch "%dino%/%%F" "models\grounding-dino-tiny\%%F" || goto fail
)
call :fetch "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt" "models\sam2.1_t.pt" || goto fail

echo [2/4] Cabinet: trained cabinet segmenter
call :stage "runs\reviewed_training_20261126_064140_915245\cabinet-segmentation\segmentation\weights\best.pt" "%target%\cabinet-seg.pt" || goto fail

echo [3/4] Pole: trained OHL segmenter and HOTOSM detector
call :stage "runs\ohl_20261126_021942_011\segmentation\weights\best.pt" "%target%\pole-seg.pt" || goto fail
call :fetch "https://huggingface.co/hotosm/streetlevel-poles-yolov8s/resolve/af1b7c2a6bbb39d2715e2f367851798f1095be64/best.pt" "%target%\hotosm-pole-det.pt" || goto fail

echo [4/4] Wire: trained TTPLA segmenter
call :stage "runs\ttpla_20261126_013256_643\segmentation\weights\best.pt" "%target%\wire-tower-seg.pt" || goto fail
echo Model files prepared successfully.
popd
exit /b 0

:fetch
if exist "%~2" for %%A in ("%~2") do if %%~zA GTR 0 (
  echo Cached: %~2
  exit /b 0
)
curl.exe --fail --location --retry 3 --connect-timeout 20 --progress-bar --output "%~2.part" "%~1" || exit /b 1
move /y "%~2.part" "%~2" >nul
exit /b %errorlevel%

:stage
if not exist "%~1" (
  echo Local checkpoint missing: %~1
  exit /b 1
)
copy /y "%~1" "%~2.part" >nul || exit /b 1
move /y "%~2.part" "%~2" >nul
exit /b %errorlevel%

:fail
echo Model preparation failed. See the error above.
popd
exit /b 1
