# create aks
az aks create \
  --resource-group stocks \
  --name myakscluster \
  --node-count 1 \
  --nodepool-name userpool \
  --node-vm-size Standard_B2s \
  --enable-addons monitoring \
  --enable-cluster-autoscaler \
  --min-count 0 \
  --max-count 1 \
  --generate-ssh-keys


# add gpu node pool then create nvidia-device-plugin-ds.yaml and kubectl apply -f nvidia-device-plugin-ds.yaml to enable nvidia on pods
az aks nodepool add --resource-group stocks --cluster-name myakscluster --name gpupool --node-vm-size Standard_NC4as_T4_v3 --node-count 1 --min-count 1 --max-count 2 --enable-cluster-autoscaler --labels gpu=true --aks-custom-headers EnableNvidiaDriver=True --mode system

# Start the Aks Cluster
az aks start --name myakscluster --resource-group stocks

# Ensure ACR and AKS Are Linked
az aks update -n myakscluster -g stocks --attach-acr stocksacr

# fetch credentials into your kubeconfig (overwrite if needed)
az aks get-credentials --resource-group stocks --name myakscluster --overwrite-existing

# Stop Aks cluster before leaving
az aks stop --name myakscluster --resource-group stocks

