# Cómo subir el proyecto a GitHub (con commits de las dos personas)

La rúbrica pide ver **commits de ambos integrantes** y la declaración de uso de IA. Los commits deben reflejar trabajo real
de cada quien: repártanse partes (por ejemplo, una persona los tutoriales de TensorFlow y la otra los de PyTorch; una la API,
la otra el informe y las pruebas con fotos de campo).

## 1. Crear el repositorio (una persona)
1. En github.com: **New repository** → nombre `proyecto-maiz` → *Public* (o *Private* y agregar al profesor) → **sin** README ni .gitignore.
2. *Settings → Collaborators → Add people*: agregar a la otra persona (y al profesor si es privado).

## 2. Primer commit (persona A), desde la carpeta del proyecto
```bash
git init -b main
git config user.name  "Nombre Apellido"
git config user.email "correo-de-su-cuenta-de-github@ejemplo.com"
git add .
git commit -m "Estructura inicial: src, api, Dockerfile y notebook"
git remote add origin https://github.com/USUARIO/proyecto-maiz.git
git push -u origin main
```
El correo debe ser el de su cuenta de GitHub (o el correo `noreply` de GitHub); si no, el commit no se asocia a su perfil.

## 3. La otra persona (persona B)
```bash
git clone https://github.com/USUARIO/proyecto-maiz.git
cd proyecto-maiz
git config user.name  "Nombre Apellido"
git config user.email "su-correo-de-github@ejemplo.com"
# ...agregar sus archivos...
git add tutoriales/
git commit -m "Tutoriales de PyTorch ejecutados (1 a 8)"
git pull --rebase origin main      # trae lo de la otra persona antes de subir
git push
```

## 4. Qué commits conviene hacer (cada uno con un mensaje que diga qué cambió)
| Persona | Ejemplo de commit |
|---|---|
| A | notebook ejecutado en Colab (*Archivo → Guardar una copia en GitHub*), `modelos/` desde `resultados_colab.zip` |
| B | tutoriales ejecutados en `tutoriales/`, fotos de campo en `campo/`, resultados de la API con esas fotos |
| A y B | README completo (tablas y declaración de IA), informe, `mediciones/` |

## 5. Enlace de Colab del notebook
Cuando el notebook esté en GitHub, el enlace es:
`https://colab.research.google.com/github/USUARIO/proyecto-maiz/blob/main/notebook/proyecto_integrador_maiz.ipynb`

Para que el notebook **ejecutado** quede en el repositorio: ábranlo desde ese enlace, *Ejecutar todo*, y luego
*Archivo → Guardar una copia en GitHub* (así se conservan las salidas). Para el enlace de entrega pueden usar *Compartir →
Cualquier persona con el enlace puede ver*.

## 6. Antes de entregar
- `modelos/` contiene `config.json`, `modelo.tflite` y `modelo_q.tflite` (si no, `docker build` falla).
- Probar en una carpeta limpia: `git clone` → `docker build -t maiz-api .` → `docker run -p 8000:8000 maiz-api` → abrir http://localhost:8000.
- Los `[COMPLETAR]` del README, del notebook y del informe están llenos (buscar con `grep -rn "COMPLETAR" .`).
- La declaración de uso de IA es la misma en README, notebook e informe.
- No subir `kaggle.json` ni claves (el `.gitignore` ya los excluye).
