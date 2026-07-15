# 모델별 최소 독립 실행형 Graph Baselines

각 baseline 파일에는 다음 항목만 포함되어 있습니다.

- 해당 baseline 모델과 그 모델이 직접 사용하는 내부 연산
- 데이터셋 로더 및 그래프 전처리
- 학습, 검증, 테스트, early stopping
- CSV/JSON 결과 저장
- 해당 모델에 필요한 CLI 옵션

다른 baseline의 전체 모델 클래스, 공용 모델 레지스트리, 다른 모델 전용 CLI 옵션, 사용하지 않는 import와 최상위 함수는 제거했습니다. 각 baseline 파일은 다른 로컬 Python 파일을 import하지 않으므로 파일 하나만 복사해서 실행할 수 있습니다.

## 데이터셋 인덱스

- `0`: Cora
- `1`: Citeseer
- `2`: Pubmed
- `3`: ChameleonFiltered
- `4`: SquirrelFiltered
- `5`: Actor
- `6`: Cornell
- `7`: Texas
- `8`: Wisconsin

Cora, Citeseer, Pubmed는 PyTorch Geometric `Planetoid`의 `public` split과 feature normalization을 사용합니다.

## 설치

전체 baseline을 모두 실행할 환경은 다음 명령으로 준비할 수 있습니다.

```bash
pip install -r requirements.txt
```

일부 파일은 필요한 선택적 라이브러리만 import합니다. 예를 들어 일반 GCN/MLP/GAT 파일은 SciPy 또는 scikit-learn을 import하지 않으며, H2GCN·Geom-GCN·CGNN·L2DGCN 등에서만 필요한 패키지를 불러옵니다.

## 독립 실행 예시

```bash
# Cora에서 GCN
python gcn.py 0

# Citeseer에서 GAT 빠른 실행
python gat.py 1 --quick --runs 1

# Pubmed에서 GPRGNN
python gprgnn.py 2 --device cuda

# 데이터 다운로드 없는 1-epoch synthetic 검사
python gcn.py --self-test
```

결과는 기본적으로 `./baseline_results`에 저장됩니다.

```text
Cora_gcn.csv
Cora_gcn.json
```

## 여러 baseline 실행

`all_baselines.py`에는 모델 구현이 중복 포함되어 있지 않습니다. 같은 디렉터리에 있는 독립 실행 파일들을 순차적으로 호출하는 경량 launcher입니다.

```bash
# 전체 baseline
python all_baselines.py 0

# 일부 baseline
python all_baselines.py 0 --models GCN,GAT,GPRGNN --quick --runs 1

# 전체 파일 self-test
python all_baselines.py --self-test
```

`all_baselines.py`만 단독으로 복사하면 동작하지 않으며, launcher 사용 시에는 sibling baseline 파일들이 함께 있어야 합니다. 반면 `gcn.py`, `gat.py` 등 각각의 baseline 파일은 단독 실행 가능합니다.

## 포함된 baseline 파일

```text
mlp.py
gcn.py
gat.py
gcnii.py
h2gcn.py
geom_gcn.py
gprgnn.py
fagcn.py
acm_gcn.py
glognn.py
gbk_gnn.py
auto_heg.py
pcnet.py
tfe_gnn.py
cgnn.py
l2dgcn.py
gesc.py
```

## 정리 결과

기존 standalone 파일은 모델마다 약 2,244줄이었으며, 정리 후 파일은 약 739~1,145줄입니다. 17개 baseline 전체 기준 Python 코드 줄 수는 약 62.5% 감소했습니다. Auto-HeG와 GESC는 baseline 자체에 여러 내부 연산 또는 복소수 연산·후처리가 포함되어 있어 다른 파일보다 상대적으로 큽니다.
