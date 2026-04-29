# Vercel Deployment (EduTech_AI)

## 1) Install Vercel CLI

```powershell
npm i -g vercel
```

## 2) Login

```powershell
vercel login
```

## 3) Deploy

```powershell
cd C:\Users\Prajit\Documents\Playground\EduTech_AI
vercel
```

For production:

```powershell
vercel --prod
```

## Notes

- This project is configured with `vercel.json` and `api/index.py`.
- SQLite runs at `/tmp/edutech.db` on Vercel (ephemeral). Data is not permanent across cold starts/redeploys.
- For persistent production data, migrate to an external database (e.g., Neon/Postgres, Supabase, PlanetScale).
