# CV d'exemple

Cinq CV **fictifs** (aucune personne réelle) pour essayer l'interface et l'endpoint `POST /api/v1/rank/files`.
Exemple : l'offre « Python Backend Developer » de `data/job_offers.json` doit classer `backend_developer.txt` en premier.

```bash
curl -F "job_description=Python backend developer with FastAPI, Docker, Kubernetes and AWS" \
     -F "files=@data/samples/backend_developer.txt" -F "files=@data/samples/executive_chef.txt" \
     -F "files=@data/samples/data_analyst.txt" http://localhost:8000/api/v1/rank/files
```
