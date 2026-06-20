# Containers Starter

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/cloudflare/templates/tree/main/containers-template)

![Containers Template Preview](https://imagedelivery.net/_yJ02hpOMj_EnGvsU2aygw/5aba1fb7-b937-46fd-fa67-138221082200/public)

<!-- dash-content-start -->

This is a [Container](https://developers.cloudflare.com/containers/) starter template.

It demonstrates basic Container configuration, launching and routing to individual container, load balancing over multiple container, running basic hooks on container status changes.

<!-- dash-content-end -->

Outside of this repo, you can start a new project with this template using [C3](https://developers.cloudflare.com/pages/get-started/c3/) (the `create-cloudflare` CLI):

```bash
npm create cloudflare@latest -- --template=cloudflare/templates/containers-template
```

## Getting Started

First, run:

```bash
bun install
```

Then run the development server:

```bash
bun run dev
```

Open [http://localhost:8787](http://localhost:8787) with your browser to see the result.

You can start editing your Worker by modifying `src/index.ts` and you can start
editing your Container by editing the content of `container_src`.

## Deploying To Production

| Command          | Action                                |
| :--------------- | :------------------------------------ |
| `bun run deploy` | Deploy your application to Cloudflare |

### GitHub Actions auto deploy

This repo deploys automatically on pushes to `main` using `.github/workflows/deploy.yml`. The workflow runs on Blacksmith's `blacksmith-4vcpu-ubuntu-2404` runner, installs Node.js 24 for Wrangler, and configures Blacksmith's Docker builder before `wrangler deploy` builds the container image.

Configure these repository secrets in GitHub before relying on the workflow:

- `CLOUDFLARE_API_TOKEN` - a Cloudflare API token scoped to the target account with Workers Scripts edit access.
- `CLOUDFLARE_ACCOUNT_ID` - the Cloudflare account ID that owns the Worker.

## Learn More

To learn more about Containers, take a look at the following resources:

- [Container Documentation](https://developers.cloudflare.com/containers/) - learn about Containers
- [Container Class](https://github.com/cloudflare/containers) - learn about the Container helper class

Your feedback and contributions are welcome!
