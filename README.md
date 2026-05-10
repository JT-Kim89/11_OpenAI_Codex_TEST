# Ship Motion Dashboard

Python을 처음 사용하는 대시보드 실습용 예제입니다. `Streamlit`으로 화면을 만들고, 입력 데이터는 `SQLite` 파일(`data/dashboard.db`)에 저장합니다.

## 데이터 구조

해석 입력의 계층 구조는 아래와 같습니다.

```text
L, B, D
  -> Loading_Condition: Ballast / FullLoad
    -> T
      -> RAO, MPM, Natural Period, Topside Acceleration
```

즉, `T`는 `L`, `B`, `D`와 동등한 설계변수가 아니라 `Ballast`, `FullLoad` 조건별 draft 값입니다.

## 권장 Python

- Python `3.12` 64-bit 권장
- Windows 설치 시 `Add python.exe to PATH` 체크 권장
- 현재 PC의 기본 `python`이 32-bit이면 최신 데이터 분석 패키지 설치가 실패할 수 있습니다.

## 기능

- `Engineering Review` 콘셉트 화면: Summary, Limit Check, Wave Spectrum, Response Spectrum, Hydrostatic & Topside
- `L`, `B`, `D` 기준 필터링 및 경향성 비교
- `Ballast`, `FullLoad` 조건별 결과 비교
- RAO에서 `B`, `D`를 고정하고 `L` 변화만 한 번에 보는 geometry sweep 선택
- `Motion RAO`, `WaveElev RAO` 주파수 응답 곡선 시각화
- MPM, Natural Period, Topside Acceleration 시각화
- `L`, `B`, `D`와 결과값 사이의 Pearson/Spearman 상관분석
- CSV/XLSX 업로드 후 SQLite 저장
- 샘플 데이터 자동 생성

## 실행 방법

```powershell
pip install -r requirements.txt
streamlit run app.py
```

브라우저가 열리지 않으면 터미널에 표시되는 주소, 보통 `http://localhost:8501`로 접속하면 됩니다.

이미 열려 있던 PowerShell에서 `python`이 예전 32-bit Anaconda로 잡히면 새 PowerShell을 열거나 아래처럼 버전을 지정해서 실행하세요.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app.py
```

## 입력 파일 형식

### Design result

```text
L,B,D,Loading_Condition,T,Heave_MPM,Roll_MPM,Pitch_MPM,Heave_Tn,Roll_Tn,Pitch_Tn,Topside_Accx,Topside_Accy,Topside_Accz
320,65,32,Ballast,19.8,6.2,8.4,7.3,11.5,20.5,14.3,0.128,0.158,0.198
320,65,32,FullLoad,24.0,5.7,7.9,6.8,12.0,21.2,14.8,0.118,0.145,0.184
```

### RAO data

RAO도 같은 계층 키인 `L`, `B`, `D`, `Loading_Condition`, `T`를 함께 넣습니다.

```text
case_name,L,B,D,Loading_Condition,T,rao_type,dof,frequency,amplitude,phase_deg
Case-320-65-32-Ballast-T19.8,320,65,32,Ballast,19.8,Motion RAO,Heave,0.25,0.83,-92.5
Case-320-65-32-FullLoad-T24.0,320,65,32,FullLoad,24.0,Motion RAO,Heave,0.25,0.74,-88.1
```

## 초보자용 사용 순서

1. 앱을 실행합니다.
2. 왼쪽 사이드바에서 `Add sample data`를 누릅니다.
3. `Design Results`, `Correlation`, `RAO` 탭을 눌러 그래프를 확인합니다.
4. 실제 데이터가 있으면 `Data Input` 탭에서 CSV 또는 XLSX를 업로드합니다.
