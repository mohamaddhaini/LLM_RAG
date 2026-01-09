# Login to Azure
az login --use-device-code

# create acr
az acr create --resource-group stocks --name stocksacr --sku Standard --admin-enabled true

# login to ACR before pushing docker image and after each start of the cluster
az acr login --name stocksacr --resource-group stocks


# Create a Service Principal with Contributor on the resource group
az ad sp create-for-rbac \
  --name "bowlqa-sp" \
  --role "Contributor" \
  --scopes "/subscriptions/<SUBSCRIPTION_ID>/resourceGroups/<RESOURCE_GROUP>" \
  --sdk-auth