# News Memory Eval

Código y datos del TFM *Gestión de memoria persistente para la adaptación continua de sistemas basados en LLM*.

Compara estrategias de memoria con un LLM local en dos cargas de trabajo:

- **Noticias de GOV.UK** (febrero de 2025 a septiembre de 2026), reproducidas día a día,
  con 204 preguntas sobre cargos del Gobierno británico.
- **LongMemEval-S**, un subconjunto de 130 preguntas (70 *knowledge-update* y 60
  *temporal-reasoning*).

Condiciones: `no_memory`, `recent`, `rag`, `mem0`, `mem0_add` (mem0 sin la etapa de
actualización) y `oracle`.

## Instalación, Estructura y ejecución

_A continuación se explicarán los pasos que se deben seguir para poner en funcionamiento el proyecto creado._

## Pre-requisitos

_Este proyecto necesita tener una versión de **python** igual o superior a la 3.12. Para comprobar su versión de python utilice el siguiente comando:_

```
python --version
```

_En caso de no tener python instalado remítase a la página oficial de [python](https://www.python.org/downloads/)._

Además debe tener instalada la version de [Ollama](https://ollama.com) 0.40.16 con estos modelos:
- gemma4:12b: Lector y modelo de mem0
- nomic-embed-text: Embeddings (en CPU)
- gpt-oss:20b: Comprobador de evidencias y juez de LongMemEval

_Para conocer la versión de Ollama se puede usar el comando:_

```
ollama --version
```

### Instalación

_Una vez que tenga una distribución de python y Ollama instalado, puede proceder a la creación del entorno de trabajo siguiendo los pasos que se muestran a continuación._

_Creación del entorno virtual (opcional)_

```
python -m venv .venv
```

_Activación del entorno virtual (opcional - depende del paso anterior)_

```
.venv\Scripts\activate
```

_Instalación de dependencias._

```
pip install -r requirements.txt
```

### Estructura

La estructura del proyecto es por carpeta y el contenido de cada uno es el siguiente:

- download/: Descarga de GOV.UK y LongMemEval
- data/gov_uk/: Corpus de noticias
- harness/: Interfaces comunes con Ollama para llamar a los modelos embeddings y llm desde diferentes partes del sistema
- build/: Construcción de las preguntas
- dataset/: Salidas de cada paso de la construcción
- questions/: Preguntas (`final.jsonl`, `final_end.jsonl`, `final_lme.jsonl`)
- eval/: Implementación de banco de pruebas, puntuación y estadística
- eval/memory/: Implementación de las estrategias de memorias propuestas
- prompts/: Prompts del lector, de mem0, del comprobador y del juez
- results/: Respuestas, puntuaciones y estadísticas

### Ejecución

La configuración está en `settings.py` y las rutas en `paths.py`.

Todos los comandos se ejecutan desde la raíz con `python -m`.

_El corpus de GOV.UK ya está en el repo. LongMemEval se descarga._

_La ejecucion de la creación de preguntas es opcional y llevan procedimientos manuales. Las salidas ya están en `dataset/` y `questions/`._

_`names_draft` y `roles_draft` generan borradores que se revisaron a mano._


Descarga de datos de LongMemEval:

```
python -m download.longmemeval
```

Generación de preguntas (_Opcional_):

_IMPORTANTE: python -m build.evidence utiliza un modelo de Ollama. Para las pruebas se utilizó "gpt-oss:20b" con razonamiento bajo. Puede que ejecutarlo nuevamente no de los mismos resultados exactos_

_IMPORTANTE: los archivos manual_removals.json, role_holders_reviewed.json y evidence_reviewed.json se deben crear revisar y modificar a partir de las versiones generadas en pasos anteriores. Para facilitarlo se usan los scripts names_draft y roles_draft_

_IMPORTANTE: para la reproducción exacta se deben dejar las preguntas originales ya que la creación de las preguntas no es un proceso determinista_

```
python -m build.corpus
python -m build.role_holders
python -m build.evidence
python -m build.names_draft
python -m build.roles_draft
python -m build.registry
python -m build.plan
python -m build.questions
python -m build.end_questions
python -m build.lme
```

Ejecución y evaluación del banco de pruebas sobre las noticias:

_Las estrategias que se pueden evaluar en esta ejecución del banco de pruebas son no_memory, oracle, rag, mem0 y mem0_add_

_IMPORTANTE: para ejecutar score se deben tener todas las estrategias ya procesadas._

```
python -m eval.run <condición>
python -m eval.score
```

Ejecución y evaluación del banco de pruebas sobre las noticias al final del período:

_Las estrategias que se pueden evaluar en esta ejecución del banco de pruebas son no_memory, rag, mem0 y mem0_equal (es la misma estrategia que mem0 pero con un límite de caracteres menor a la entrada del lector)_

```
python -m eval.run_end <condición>
python -m eval.score final_end
```

Ejecución y evaluación del banco de pruebas sobre un subconjunto de preguntas de LongMemEval:

_Las estrategias que se pueden evaluar en esta ejecución del banco de pruebas son no_memory, oracle, rag, mem0 y mem0_add_

_IMPORTANTE: eval.judge_lme ejecuta un llm para decidir si la respuesta es correcta o no_

```
python -m eval.run_lme <condición>
python -m eval.judge_lme <condición>
python -m eval.score_lme
```

Para calcular las estadísticas se debe primero ejecutar l calculo de tokens a partir de las respuestas de cada estrategia.

_El cálculo de tokens y caracteres que recibe el lector en cada condición se calculan con todas las cargas de trabajo así que el orden de ejecución importa._

```
python -m eval.tokens
```

Finalmente las estadísticas utilizadas en la memoria se imprimen por consola con el comando:

```
python.exe -m eval.stats
```

_También se generan archivos intermedios que sirvieron para comprobar el correcto funcionamiento del sistema_

### Tiempos (RTX 3080 Laptop, 8 GB VRAM)

Es importante tener en cuenta que hay estrategias que demoran varios días en escribir el contenido de la memoria (por eso se hizo un sistema de reanudación). A continuación se muestra una tabla con el tiempo aproximado que demora cada una en el hardware donde se realizaron los experimentos.

| Estrategia | Noticias | LongMemEval |
|---|---|---|
| `mem0` | 116 h | 43 h |
| `mem0_add` | 35 h | 14 h |
| `rag` | 2 h | 3 h |
| Resto | Minutos | Minutos |

## Licencias y datos de terceros

- **Código.** MIT, en `LICENSE`.
- **Corpus de GOV.UK.** Contains public sector information licensed under the Open Government Licence v3.0. [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **LongMemEval.** MIT, en `LICENSES/LongMemEval-MIT.txt`. Los datos se descargan y no se redistribuyen.
- **mem0.** Apache 2.0, en `LICENSES/mem0-Apache-2.0.txt`.
- **Base vectorial.** Basada en el tutorial [Make your own RAG](https://huggingface.co/blog/ngxson/make-your-own-rag) de Hugging Face.